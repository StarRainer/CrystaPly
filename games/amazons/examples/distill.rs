//! Stream complete self-play games and search distributions into a local shard.
use crystaply_amazons::{Action, Board, Square, neural::Network};
use crystaply_engine::{Game, Puct, TreePosition, Uct, Visits, policy_search, tree_policy};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc,
};
use std::time::Duration;

fn next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn square(s: Square) -> u8 {
    let (x, y) = s.xy();
    8 * y + x
}

// Sample directly from the recorded search distribution.
fn choose(actions: &[(Action, u32)], rng: &mut u64) -> Action {
    let total: u64 = actions.iter().map(|(_, n)| u64::from(*n)).sum();
    let mut sample = ((u128::from(next(rng)) * u128::from(total)) >> 64) as u64;
    for &(action, count) in actions {
        if sample < u64::from(count) {
            return action;
        }
        sample -= u64::from(count);
    }
    unreachable!("expected a nonempty search distribution")
}

fn encode(bytes: &mut Vec<u8>, board: Board, id: u64, target: &Visits<Action>) -> usize {
    let (a, b, obstacles, shooter) = board.planes();
    for bits in [id, a, b, obstacles] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    bytes.push(shooter.map(square).unwrap_or(64));
    let offset = bytes.len();
    bytes.push(0);
    bytes.extend_from_slice(&(target.actions.len() as u16).to_le_bytes());
    bytes.extend_from_slice(&target.value.to_le_bytes());
    for &(action, visits) in &target.actions {
        let (src, dst) = match action {
            Action::Move { from, to } => (square(from), square(to)),
            Action::Shoot { to } => (64, square(to)),
        };
        bytes.extend_from_slice(&[src, dst]);
        bytes.extend_from_slice(&visits.to_le_bytes());
    }
    offset
}

type Teacher = dyn Fn(Board, u32, u64) -> Visits<Action> + Sync;

fn student<const C: usize>(model: Network<C>) -> Box<Teacher> {
    Box::new(move |board, visits, _| {
        let result = policy_search(
            board,
            Duration::MAX,
            visits,
            Puct::default(),
            |pos, actions| {
                let pred = model.predict(pos);
                for (action, logit) in actions {
                    *logit = pred.logit(*action);
                }
                pred.value
            },
        )
        .unwrap();
        let mut target = result.root;
        if result.solved > 0 {
            for (action, count) in &mut target.actions {
                *count = u32::from(*action == result.path[0]);
            }
        }
        target
    })
}

#[derive(Clone, Copy, Default)]
struct Sampling {
    // Before this turn, spend a multiple of the base budget on one in N decisions.
    deepen: Option<(usize, u32, u32)>,
    // From this turn onward, sample one in N actions and otherwise take the mode.
    sharpen: Option<(usize, u32)>,
}

fn one_in(n: u32, rng: &mut u64) -> bool {
    (u128::from(next(rng)) * u128::from(n)) >> 64 == 0
}

impl Sampling {
    fn budget(self, ply: usize, visits: u32, rng: &mut u64) -> u32 {
        let base = if ply.is_multiple_of(2) {
            visits
        } else {
            (visits / 2).max(1)
        };
        match self.deepen {
            Some((before, n, factor)) if ply / 2 < before && one_in(n, rng) => base * factor,
            _ => base,
        }
    }

    fn select(self, ply: usize, actions: &[(Action, u32)], rng: &mut u64) -> Action {
        match self.sharpen {
            Some((after, n)) if ply / 2 >= after && !one_in(n, rng) => {
                actions.iter().max_by_key(|entry| entry.1).unwrap().0
            }
            _ => choose(actions, rng),
        }
    }
}

fn game(id: u64, visits: u32, teacher: &Teacher, sampling: Sampling) -> Vec<u8> {
    let mut rng = id.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(31);
    let random_turns = (next(&mut rng) >> 61) as usize;
    let mut board = Board::default();
    let mut positions = Vec::new();
    let mut bytes = Vec::new();
    for ply in 0..=112 {
        let Some(_) = board.legal_actions().next() else {
            break;
        };
        let action = if ply < random_turns * 2 {
            board.sample(next(&mut rng)).unwrap()
        } else {
            let budget = sampling.budget(ply, visits, &mut rng);
            let target = teacher(board, budget, next(&mut rng));
            let action = sampling.select(ply, &target.actions, &mut rng);
            positions.push((encode(&mut bytes, board, id, &target), board.to_move()));
            action
        };
        board = board.advance(action);
    }
    assert!(board.legal_actions().next().is_none());
    for (at, side) in positions {
        bytes[at] = if board.to_move() == side { 0 } else { 1 };
    }
    bytes
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "distill FILE START_ID GAMES VISITS WORKERS [MODEL] \
                 [--deepen BEFORE ONE_IN FACTOR] [--sharpen AFTER ONE_IN]";
    let path = args.next().ok_or(usage)?;
    let start: u64 = args.next().ok_or(usage)?.parse()?;
    let games: usize = args.next().ok_or(usage)?.parse()?;
    let visits: u32 = args.next().ok_or(usage)?.parse()?;
    let workers: usize = args.next().ok_or(usage)?.parse()?;
    let mut model = None;
    let mut sampling = Sampling::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--deepen" if sampling.deepen.is_none() => {
                let before = args.next().ok_or(usage)?.parse()?;
                let n = args.next().ok_or(usage)?.parse()?;
                let factor = args.next().ok_or(usage)?.parse()?;
                if n == 0 || factor == 0 || visits.checked_mul(factor).is_none() {
                    return Err(usage.into());
                }
                sampling.deepen = Some((before, n, factor));
            }
            "--sharpen" if sampling.sharpen.is_none() => {
                let after = args.next().ok_or(usage)?.parse()?;
                let n = args.next().ok_or(usage)?.parse()?;
                if n == 0 {
                    return Err(usage.into());
                }
                sampling.sharpen = Some((after, n));
            }
            _ if model.is_none() && !arg.starts_with("--") => model = Some(arg),
            _ => return Err(usage.into()),
        }
    }
    let teacher: Box<Teacher> = if let Some(path) = model {
        let bytes = std::fs::read(path)?;
        match bytes.get(8..12) {
            Some([16, 0, 0, 0]) => student(Network::<16>::load(&bytes)?),
            Some([24, 0, 0, 0]) => student(Network::<24>::load(&bytes)?),
            Some([32, 0, 0, 0]) => student(Network::<32>::load(&bytes)?),
            Some([48, 0, 0, 0]) => student(Network::<48>::load(&bytes)?),
            _ => return Err("unsupported model width".into()),
        }
    } else {
        Box::new(|board, visits, seed| tree_policy(board, visits, Uct::default(), seed).unwrap())
    };
    if games == 0 || visits == 0 || workers == 0 || start.checked_add(games as u64).is_none() {
        return Err(usage.into());
    }
    let mut out = BufWriter::new(File::create_new(path)?);
    out.write_all(b"CPAZ01\0\0")?;
    let counter = AtomicUsize::new(0);
    let began = std::time::Instant::now();
    std::thread::scope(|scope| -> std::io::Result<()> {
        let (tx, rx) = mpsc::sync_channel(workers);
        for _ in 0..workers.min(games) {
            let tx = tx.clone();
            let counter = &counter;
            let teacher = teacher.as_ref();
            scope.spawn(move || {
                loop {
                    let i = counter.fetch_add(1, Ordering::Relaxed);
                    if i >= games {
                        break;
                    }
                    if tx
                        .send(game(start + i as u64, visits, teacher, sampling))
                        .is_err()
                    {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for (i, game) in rx.iter().enumerate() {
            out.write_all(&game)?;
            if (i + 1) % 100 == 0 || i + 1 == games {
                out.flush()?;
                eprintln!(
                    "{}/{} games in {:.1}s",
                    i + 1,
                    games,
                    began.elapsed().as_secs_f32()
                );
            }
        }
        Ok(())
    })?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_schedule_keeps_budget_and_rng_stream() {
        let mut rng = 13;
        for (ply, n) in [9, 4, 9, 4].into_iter().enumerate() {
            assert_eq!(Sampling::default().budget(ply, 9, &mut rng), n);
        }
        assert_eq!(rng, 13);
        let actions: Vec<_> = Board::default().legal_actions().map(|a| (a, 1)).collect();
        let mut reference = rng;
        assert_eq!(
            Sampling::default().select(0, &actions, &mut rng),
            choose(&actions, &mut reference)
        );
        assert_eq!(rng, reference);
    }

    #[test]
    fn schedule_changes_at_complete_turn_boundaries() {
        let mut rng = 17;
        let schedule = Sampling {
            deepen: Some((1, 1, 3)),
            sharpen: Some((1, 8)),
        };
        let counts = [0, 1, 2, 3].map(|ply| schedule.budget(ply, 5, &mut rng));
        assert_eq!(counts, [15, 6, 5, 2]);
        let mut actions: Vec<_> = Board::default().legal_actions().map(|a| (a, 1)).collect();
        actions[0].1 = 2;
        let original = actions.clone();
        let best = (0..128)
            .filter(|_| schedule.select(2, &actions, &mut rng) == actions[0].0)
            .count();
        assert!((90..128).contains(&best));
        assert_eq!(actions, original);
    }
}
