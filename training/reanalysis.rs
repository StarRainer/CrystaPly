//! Replay complete games. A zero budget advances along the historical move.
#[path = "batch.rs"]
mod batch;
#[path = "targets.rs"]
mod targets;
use batch::{Local, Scheduler, Task};
pub use batch::{Result, wire::Layout};
use crystaply_engine::neural::PolicyRow;
use crystaply_engine::{Puct, TreePosition, policy_search};
use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};
use targets::SearchTarget;

struct Decision<P: TreePosition> {
    board: Option<P>,
    visits: u32,
    index: u16,
    phase: u8,
    result: Option<(SearchTarget<P::Action>, Duration)>,
}

impl<P: TreePosition> Task<P> for Decision<P> {
    type Played = ();
    fn next(&mut self) -> Option<(P, u32)> {
        Some((self.board.take()?, self.visits))
    }
    fn accept(&mut self, target: SearchTarget<P::Action>, elapsed: Duration) {
        self.result = Some((target, elapsed));
    }
}

struct Window<P: TreePosition> {
    games: Vec<(u64, usize)>,
    jobs: Vec<Decision<P>>,
    retained: usize,
    largest: usize,
}

type Initial<P> = fn(&mut std::str::SplitWhitespace<'_>) -> Result<(P, u16)>;

impl<P: TreePosition> Window<P> {
    fn new() -> Self {
        Self {
            games: Vec::new(),
            jobs: Vec::new(),
            retained: 0,
            largest: 0,
        }
    }

    fn replay(
        &mut self,
        line: &str,
        initial: Initial<P>,
        index: fn(P::Action) -> usize,
        pool: Option<&Scheduler>,
    ) -> Result<()> {
        self.retained += line.len();
        let mut fields = line.split_whitespace();
        let id: u64 = fields.next().ok_or("missing game ID")?.parse()?;
        let (mut board, mut decision) = initial(&mut fields)?;
        let mut phase = 0u8;
        let start = self.jobs.len();
        while let Some(played) = fields.next() {
            let played: u16 = played.parse()?;
            let visits: u32 = fields.next().ok_or("missing decision budget")?.parse()?;
            let action = board
                .legal_actions()
                .find(|&a| index(a) == usize::from(played))
                .ok_or("illegal replay action")?;
            if visits > 0 {
                if let Some(pool) = pool {
                    // Before cloning the board, account for its history, the
                    // retained visit vector and the growing encoded frame.
                    let actions = board.legal_actions().count();
                    self.retained += 3 * std::mem::size_of::<Decision<P>>()
                        + 256
                        + 16 * (usize::from(decision) + 1)
                        + actions * (std::mem::size_of::<(P::Action, u32)>() + 18);
                    self.largest = self.largest.max(pool.reservation::<P>(visits));
                    if self.retained + self.largest > pool.memory {
                        return Err("replay window and search exceed memory allowance".into());
                    }
                }
                self.jobs.push(Decision {
                    board: Some(board.clone()),
                    visits,
                    index: decision,
                    phase,
                    result: None,
                });
            }
            let next = board.advance(action);
            phase = if next.to_move() == board.to_move() {
                phase + 1
            } else {
                0
            };
            board = next;
            decision += 1;
        }
        if board.legal_actions().next().is_some() || self.jobs.len() == start {
            return Err("incomplete or empty game".into());
        }
        self.games.push((id, self.jobs.len()));
        Ok(())
    }

    fn encode(&self, index: fn(P::Action) -> usize, stats: &mut batch::Stats) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        let mut start = 0;
        for &(id, end) in &self.games {
            let frame = data.len();
            data.extend_from_slice(&[0; 4]);
            data.extend_from_slice(&id.to_le_bytes());
            for decision in &self.jobs[start..end] {
                let (search, elapsed) = decision.result.as_ref().ok_or("missing search result")?;
                if search.capacity_limited {
                    stats.limited.push((id, decision.index, decision.phase));
                }
                data.extend_from_slice(&decision.index.to_le_bytes());
                data.push(decision.phase);
                data.extend_from_slice(&u64::try_from(elapsed.as_nanos())?.to_le_bytes());
                search.write_header(&mut data, |a| index(a) as u16);
                for &(action, visits) in &search.root.actions {
                    data.extend_from_slice(&u16::try_from(index(action))?.to_le_bytes());
                    data.extend_from_slice(&visits.to_le_bytes());
                }
            }
            let size = u32::try_from(data.len() - frame - 4)?;
            data[frame..frame + 4].copy_from_slice(&size.to_le_bytes());
            start = end;
        }
        Ok(data)
    }
}

pub fn serve<P: TreePosition>(
    initial: Initial<P>,
    layout: Layout<P>,
    bytes: &[u8],
    evaluate: impl Fn(&P, &mut [(P::Action, f32)]) -> f32,
    evaluate_batch: impl Fn(&mut [PolicyRow<'_, P>]),
) -> Result<()> {
    let mut args = std::env::args().skip(2);
    let index = layout.index;
    let max_actions = layout.max_actions;
    let mut scheduler = match args.next().as_deref() {
        None => None,
        Some("--remote") => {
            return batch::wire::serve(bytes, layout, &evaluate, args, |data, pool, channel| {
                let mut window = Window::new();
                for line in std::str::from_utf8(data)?.lines() {
                    if window.games.len() >= 16 {
                        return Err("reanalysis window too large".into());
                    }
                    window.replay(line, initial, index, Some(pool))?;
                }
                pool.run(&mut window.jobs, channel, window.retained)?;
                window.encode(index, &mut pool.stats)
            });
        }
        Some("--batch-cpu") => Some(Scheduler::parse(&mut args, max_actions)?),
        _ => return Err("unknown reanalysis option".into()),
    };
    if args.next().is_some() {
        return Err("unexpected scheduler option".into());
    }
    let mut stats = batch::Stats::default();
    let mut stdout = io::stdout().lock();
    let mut lines = io::stdin().lock().lines();
    // A whole game is never split across input windows.
    let limit = if scheduler.is_some() { 16 } else { 1 };
    loop {
        let mut window = Window::new();
        for line in lines.by_ref().take(limit) {
            window.replay(&line?, initial, index, scheduler.as_ref())?;
        }
        if window.jobs.is_empty() {
            break;
        }
        if let Some(pool) = &mut scheduler {
            pool.run(
                &mut window.jobs,
                &mut Local(&evaluate_batch),
                window.retained,
            )?;
        } else {
            for job in &mut window.jobs {
                let (board, visits) = job.next().unwrap();
                let start = Instant::now();
                let eval = targets::checked(|position: &P, actions: &mut [(P::Action, f32)]| {
                    let before = Instant::now();
                    let value = evaluate(position, actions);
                    stats.evaluation += before.elapsed();
                    stats.evaluations += 1;
                    value
                });
                let result = policy_search(board, Duration::MAX, visits, Puct::default(), eval)
                    .expect("expected a nonterminal replay position");
                let target = SearchTarget::from_policy(result, visits);
                stats.full += usize::from(target.capacity_limited);
                job.accept(target, start.elapsed());
            }
        }
        let report = if let Some(pool) = &mut scheduler {
            &mut pool.stats
        } else {
            &mut stats
        };
        stdout.write_all(&window.encode(index, report)?)?;
        stdout.flush()?;
    }
    if let Some(pool) = scheduler {
        eprintln!("{}", pool.stats.report());
    } else {
        // A synchronous search has no measured batch or queue stages.
        eprintln!(
            r#"{{"limited":[{}],"full":{},"evaluations":{},"evaluation_ns":{}}}"#,
            stats.limited_keys(),
            stats.full,
            stats.evaluations,
            stats.evaluation.as_nanos()
        );
    }
    Ok(())
}
