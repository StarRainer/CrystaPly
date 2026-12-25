//! Stream complete self-play games and search distributions into a local shard.
use crystaply_amazons::{
    Action, Board, Square,
    neural::{Predictor, load_model},
};
use crystaply_engine::{Game, Puct, TreePosition, Uct, Visits, policy_search, tree_policy};
use std::time::Duration;

#[path = "../../../training/selfplay.rs"]
mod selfplay;
use selfplay::{choose, next};

fn encode(bytes: &mut Vec<u8>, board: Board, id: u64, target: &Visits<Action>) -> usize {
    let (a, b, obstacles, shooter) = board.planes();
    for bits in [id, a, b, obstacles] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    bytes.push(shooter.map(Square::index).unwrap_or(64));
    let offset = bytes.len();
    bytes.push(0);
    bytes.extend_from_slice(&(target.actions.len() as u16).to_le_bytes());
    bytes.extend_from_slice(&target.value.to_le_bytes());
    for &(action, visits) in &target.actions {
        let (src, dst) = action.policy_indices();
        bytes.extend_from_slice(&[src, dst]);
        bytes.extend_from_slice(&visits.to_le_bytes());
    }
    offset
}

type Teacher = dyn Fn(Board, u32, u64) -> Visits<Action> + Sync;

fn neural_teacher(model: Box<dyn Predictor>) -> Box<Teacher> {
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
        neural_teacher(load_model(&std::fs::read(path)?)?)
    } else {
        Box::new(|board, visits, seed| tree_policy(board, visits, Uct::default(), seed).unwrap())
    };
    if games == 0 || visits == 0 || workers == 0 || start.checked_add(games as u64).is_none() {
        return Err(usage.into());
    }
    selfplay::generate(path, b"CPAZ01\0\0", start, games, workers, |id| {
        game(id, visits, teacher.as_ref(), sampling)
    })?;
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
