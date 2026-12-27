//! Bounded round-robin searches. Timed decisions run in isolation.
#[path = "wire.rs"]
pub mod wire;

use super::targets::SearchTarget;
use crystaply_engine::neural::PolicyRow;
use crystaply_engine::{Evaluation, PolicySearch, Puct, RootPolicy, SearchState, TreePosition};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// A replay job yields one root. A self-play game yields the next root only
/// after its preceding search has finished and the sampled move was played.
pub trait Task<P: TreePosition> {
    /// Self-play returns the sampled action. Independent replay jobs return ().
    type Played;
    fn next(&mut self) -> Option<(P, u32)>;
    fn root_policy(&self) -> RootPolicy {
        RootPolicy::default()
    }
    fn time_limit(&self) -> Option<Duration> {
        None
    }
    fn evaluated(&mut self) {}
    fn accept(&mut self, target: SearchTarget<P::Action>, elapsed: Duration) -> Self::Played;
}

pub struct Request<'a, P: TreePosition> {
    pub tree: u64,
    pub leaf: Evaluation<'a, P>,
}

pub struct Reply {
    pub tree: u64,
    pub sequence: u32,
    pub value: f32,
    pub logits: Vec<f32>,
}

pub trait Evaluator<P: TreePosition> {
    fn evaluate(&mut self, requests: &[Request<'_, P>]) -> Result<Vec<Reply>>;
}

pub struct Local<F>(pub F);

impl<P, F> Evaluator<P> for Local<F>
where
    P: TreePosition,
    F: Fn(&mut [PolicyRow<'_, P>]),
{
    fn evaluate(&mut self, requests: &[Request<'_, P>]) -> Result<Vec<Reply>> {
        let mut rows: Vec<_> = requests
            .iter()
            .map(|q| PolicyRow {
                board: q.leaf.board,
                actions: q.leaf.actions.iter().map(|&(a, _)| (a, f32::NAN)).collect(),
                value: f32::NAN,
            })
            .collect();
        (self.0)(&mut rows);
        requests
            .iter()
            .zip(rows)
            .map(|(q, row)| {
                // A reply must still refer to the same tree and legal action order.
                if !std::ptr::eq(row.board, q.leaf.board)
                    || row
                        .actions
                        .iter()
                        .map(|a| a.0)
                        .ne(q.leaf.actions.iter().map(|a| a.0))
                {
                    return Err("native evaluator reordered a batch".into());
                }
                Ok(Reply {
                    tree: q.tree,
                    sequence: q.leaf.sequence,
                    value: row.value,
                    logits: row.actions.into_iter().map(|(_, v)| v).collect(),
                })
            })
            .collect()
    }
}

pub struct Scheduler {
    pub width: usize,
    pub roots: usize,
    pub memory: usize,
    max_actions: usize,
    wait: Duration,
    generation: u64,
    pub stats: Stats,
}

#[derive(Default)]
pub struct Stats {
    sizes: std::collections::BTreeMap<usize, u64>,
    pub evaluations: u64,
    peak_reserved: usize,
    pub full: usize,
    pub limited: Vec<(u64, u16, u8)>,
    selection: Duration,
    pub evaluation: Duration,
    backup: Duration,
    queue: Duration,
}

impl Stats {
    pub fn limited_keys(&self) -> String {
        self.limited
            .iter()
            .map(|(id, i, p)| format!("[{id},{i},{p}]"))
            .collect::<Vec<_>>()
            .join(",")
    }

    pub fn report(&self) -> String {
        // Numeric fields only. Keep stdout reserved for data frames.
        let sizes = self
            .sizes
            .iter()
            .map(|(k, v)| format!(r#""{k}":{v}"#))
            .collect::<Vec<_>>()
            .join(",");
        let limited = self.limited_keys();
        format!(
            r#"{{"limited":[{limited}],"batch_sizes":{{{sizes}}},"evaluations":{},"peak_reserved":{},"full":{},"selection_ns":{},"evaluation_ns":{},"backup_ns":{},"queue_ns":{}}}"#,
            self.evaluations,
            self.peak_reserved,
            self.full,
            self.selection.as_nanos(),
            self.evaluation.as_nanos(),
            self.backup.as_nanos(),
            self.queue.as_nanos()
        )
    }
}

struct Active<P: TreePosition> {
    index: usize,
    tree: u64,
    started: Instant,
    reserved: usize,
    visits: u32,
    search: PolicySearch<P>,
}

impl Scheduler {
    pub fn parse(args: &mut impl Iterator<Item = String>, max_actions: usize) -> Result<Self> {
        let mut number =
            || -> Result<usize> { Ok(args.next().ok_or("missing scheduler option")?.parse()?) };
        let width = number()?;
        let roots = number()?;
        let memory = number()?
            .checked_mul(1024 * 1024)
            .ok_or("invalid memory budget")?;
        let wait = match args.next().as_deref() {
            Some("fixed") => Duration::MAX,
            Some(value) => Duration::from_micros(value.parse()?),
            None => return Err("missing collection timeout".into()),
        };
        if !(1..=512).contains(&width)
            || !(1..=4096).contains(&roots)
            || memory == 0
            || (wait != Duration::MAX && wait > Duration::from_secs(1))
        {
            return Err("invalid scheduler limits".into());
        }
        Ok(Self {
            width,
            roots,
            memory,
            max_actions,
            wait,
            generation: 0,
            stats: Stats::default(),
        })
    }

    /// Charge node capacity, growth peaks and scratch storage. Both supported
    /// games have at most 401 decisions and at most 402 history snapshots.
    pub fn reservation<P: TreePosition>(&self, visits: u32) -> usize {
        PolicySearch::<P>::allocation_bound(visits, self.max_actions)
            + 2 * std::mem::size_of::<P>()
            + 128 * 1024
    }

    pub fn run<P: TreePosition>(
        &mut self,
        tasks: &mut [impl Task<P>],
        backend: &mut impl Evaluator<P>,
        retained: usize,
    ) -> Result<()> {
        if retained > self.memory {
            return Err("task window exceeds memory allowance".into());
        }
        let mut ready: VecDeque<_> = (0..tasks.len()).collect();
        let mut active: VecDeque<Active<P>> = VecDeque::new();
        let mut pending = None;
        let mut used = retained;
        loop {
            while active.len() < self.roots {
                if pending.is_none() {
                    let Some(index) = ready.pop_front() else {
                        break;
                    };
                    let Some((board, visits)) = tasks[index].next() else {
                        continue;
                    };
                    pending = Some((index, board, visits));
                }
                let (index, board, visits) = pending.take().unwrap();
                let reserved = self.reservation::<P>(visits);
                if reserved > self.memory - retained {
                    return Err("tree budget cannot fit one complete search".into());
                }
                if reserved > self.memory - used {
                    pending = Some((index, board, visits));
                    break;
                }
                used += reserved;
                self.stats.peak_reserved = self.stats.peak_reserved.max(used);
                self.generation = self.generation.checked_add(1).ok_or("too many trees")?;
                let started = Instant::now();
                let mut search = PolicySearch::new(board, visits, Puct::default())
                    .ok_or("terminal search task")?
                    .with_root_policy(tasks[index].root_policy());
                if let Some(limit) = tasks[index].time_limit() {
                    if self.roots != 1 || self.width != 1 || limit.is_zero() {
                        return Err(
                            "timed search requires a positive budget and a single root and lane"
                                .into(),
                        );
                    }
                    search =
                        search.with_deadline(started.checked_add(limit).ok_or("invalid duration")?);
                }
                active.push_back(Active {
                    index,
                    tree: self.generation,
                    started,
                    reserved,
                    visits,
                    search,
                });
            }
            if active.is_empty() {
                return Ok(());
            }
            let start = Instant::now();
            let mut batch = Vec::with_capacity(self.width);
            let mut queued = None;
            let candidates = active.len();
            'collect: for _ in 0..candidates {
                let mut item = active.pop_front().unwrap();
                let state = loop {
                    if queued.is_some_and(|first: Instant| first.elapsed() >= self.wait) {
                        active.push_front(item);
                        break 'collect;
                    }
                    let current = item.search.step();
                    if current != SearchState::Running {
                        break current;
                    }
                };
                if state == SearchState::Complete {
                    used -= item.reserved;
                    self.stats.full += usize::from(item.search.full());
                    let result = item.search.into_result().ok_or("unfinished search")?;
                    tasks[item.index].accept(
                        SearchTarget::from_policy(result, item.visits),
                        item.started.elapsed(),
                    );
                    ready.push_back(item.index);
                } else {
                    batch.push(item);
                    let first = queued.get_or_insert_with(Instant::now);
                    if batch.len() == self.width || first.elapsed() >= self.wait {
                        break;
                    }
                }
            }
            self.stats.selection += start.elapsed();
            if batch.is_empty() {
                continue;
            }
            let requests: Vec<_> = batch
                .iter_mut()
                .map(|slot| Request {
                    tree: slot.tree,
                    leaf: slot.search.request().expect("pending leaf"),
                })
                .collect();
            self.stats.queue += queued.unwrap().elapsed();
            let start = Instant::now();
            let replies = backend.evaluate(&requests)?;
            self.stats.evaluation += start.elapsed();
            let start = Instant::now();
            // Validate the entire batch before committing even the first visit.
            if replies.len() != requests.len()
                || replies.iter().zip(&requests).any(|(r, q)| {
                    r.tree != q.tree
                        || r.sequence != q.leaf.sequence
                        || r.logits.len() != q.leaf.actions.len()
                        || !(-1.0..=1.0).contains(&r.value)
                        || r.logits.iter().any(|x| !x.is_finite())
                })
            {
                return Err("invalid or mismatched evaluation batch".into());
            }
            self.stats.evaluations += replies.len() as u64;
            *self.stats.sizes.entry(replies.len()).or_default() += 1;
            for (mut item, r) in batch.into_iter().zip(replies) {
                item.search.reply(r.sequence, r.value, &r.logits)?;
                tasks[item.index].evaluated();
                active.push_back(item);
            }
            self.stats.backup += start.elapsed();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crystaply_engine::Game;

    #[derive(Clone)]
    struct Position(u8);

    impl Game for Position {
        type Player = bool;
        type Action = u8;
        fn to_move(&self) -> bool {
            self.0 < 2
        }
        fn legal_actions(&self) -> impl Iterator<Item = u8> {
            0..if self.0 == 3 { 0 } else { 2 }
        }
        fn after(&self, a: u8) -> Option<Self> {
            self.legal_actions()
                .any(|x| x == a)
                .then_some(Self(self.0 + 1))
        }
    }

    impl TreePosition for Position {
        fn advance(&self, a: u8) -> Self {
            self.after(a).unwrap()
        }
        fn value(&self) -> f32 {
            0.0
        }
    }

    struct Job(u32, usize);
    impl Task<Position> for Job {
        type Played = ();
        fn next(&mut self) -> Option<(Position, u32)> {
            if self.1 > 0 {
                Some((Position(0), self.0))
            } else {
                None
            }
        }
        fn accept(&mut self, t: SearchTarget<u8>, _: Duration) {
            assert_eq!(t.root.actions.iter().map(|p| p.1).sum::<u32>(), self.0);
            self.1 -= 1;
        }
    }

    fn pool() -> Scheduler {
        Scheduler::parse(
            &mut ["4", "8", "8", "1000000"].map(str::to_owned).into_iter(),
            2,
        )
        .unwrap()
    }

    fn evaluate(rows: &mut [PolicyRow<'_, Position>]) {
        for row in rows {
            row.value = 0.;
            for (_, score) in &mut row.actions {
                *score = 0.;
            }
        }
    }

    #[test]
    fn reject_reordered_and_incomplete_native_batches() {
        for fault in 0..4 {
            let mut local = Local(|rows: &mut [PolicyRow<'_, Position>]| {
                assert_eq!(rows.len(), 2);
                if fault < 2 {
                    evaluate(rows);
                }
                match fault {
                    0 => rows.swap(0, 1),
                    1 => rows[0].actions.swap(0, 1),
                    2 => rows[0].value = 0.,
                    _ => (),
                }
            });
            assert!(
                pool()
                    .run(&mut [Job(1, 1), Job(1, 1)], &mut local, 0)
                    .is_err()
            );
        }
    }

    #[test]
    fn deadline_waits_for_the_pending_reply() {
        let mut search = PolicySearch::new(Position(0), 100, Puct::default()).unwrap();
        search.reply(0, 0.0, &[0., 0.]).unwrap_err();
        assert_eq!(search.request().unwrap().sequence, 0);
        search.reply(0, 0.0, &[0., 0.]).unwrap();
        assert_eq!(search.request().unwrap().sequence, 1);
        let mut expired = search.with_deadline(Instant::now());
        assert_eq!(expired.request().unwrap().sequence, 1);
        expired.reply(1, 0.0, &[0., 0.]).unwrap();
        assert!(expired.request().is_none());
        assert!(expired.into_result().is_some());
    }

    #[test]
    fn tails_admission_and_repeated_decisions() {
        for count in [1, 3, 4, 5] {
            let mut jobs: Vec<_> = (0..count).map(|_| Job(1, 2)).collect();
            let mut p = pool();
            p.run(&mut jobs, &mut Local(evaluate), 0).unwrap();
            assert_eq!(p.stats.evaluations, 4 * count);
            assert!(jobs.iter().all(|j| j.1 == 0));
            assert!(p.stats.sizes.keys().all(|k| *k <= 4));
        }
        let mut p = pool();
        p.memory = p.reservation::<Position>(1);
        p.run(&mut [Job(1, 1), Job(1, 1)], &mut Local(evaluate), 0)
            .unwrap();
        assert_eq!(p.stats.sizes[&1], 4);
        p.memory -= 1;
        assert!(p.run(&mut [Job(1, 1)], &mut Local(evaluate), 0).is_err());
        let mut empty: [Job; 0] = [];
        p.run(&mut empty, &mut Local(evaluate), 0).unwrap();
    }

    struct Fault(u8);
    impl Evaluator<Position> for Fault {
        fn evaluate(&mut self, q: &[Request<'_, Position>]) -> Result<Vec<Reply>> {
            let mut replies = Local(evaluate).evaluate(q)?;
            match self.0 {
                0 => replies.swap(0, 1),
                1 => replies[1].sequence += 1,
                2 => replies[1].tree = replies[0].tree,
                3 => replies[1].logits.clear(),
                4 => replies[1].value = f32::INFINITY,
                5 => replies[1].logits[0] = f32::NAN,
                _ => replies.truncate(1),
            }
            Ok(replies)
        }
    }

    #[test]
    fn failed_batches_publish_no_results() {
        for failure in 0..7 {
            let mut jobs = [Job(1, 1), Job(1, 1)];
            let mut p = pool();
            assert!(p.run(&mut jobs, &mut Fault(failure), 0).is_err());
            assert_eq!(p.stats.evaluations, 0);
            assert!(jobs.iter().all(|j| j.1 == 1));
        }
    }
}
