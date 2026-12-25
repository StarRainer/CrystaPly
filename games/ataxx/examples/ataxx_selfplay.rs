//! Generate complete Ataxx games. The reader can reconstruct every legal
//! mask, including circular-move bans, without trusting stored bitboards.
use crystaply_ataxx::{Board, Player, neural::Evaluator};
use crystaply_engine::{Game, Puct, TreePosition, policy_search};
use std::time::Duration;

#[path = "../../../training/selfplay.rs"]
mod selfplay;
use selfplay::{choose, next};

fn game(id: u64, visits: u32, eval: &Evaluator) -> Vec<u8> {
    let mut rng = id.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(31);
    let opening = (next(&mut rng) >> 61) as u16;
    let mut board = Board::default();
    let mut bytes = id.to_le_bytes().to_vec();
    bytes.extend_from_slice(&[0; 3]);
    while board.outcome().is_none() {
        let (played, target) = if board.ply() < opening {
            (board.sample(next(&mut rng)).unwrap(), Vec::new())
        } else {
            let result = policy_search(
                board.clone(),
                Duration::MAX,
                visits,
                Puct::default(),
                |b, a| eval.evaluate(b, a),
            )
            .expect("nonterminal board");
            let best = result.path[0];
            let mut target = result.root.actions;
            if result.solved == 1 || result.proven_draw {
                for (action, count) in &mut target {
                    *count = u32::from(*action == best);
                }
            }
            let played = if result.solved != 0 || result.proven_draw {
                best
            } else {
                choose(&target, &mut rng)
            };
            (played, target)
        };
        bytes.extend_from_slice(&(played.policy_index() as u16).to_le_bytes());
        bytes.extend_from_slice(&(target.len() as u16).to_le_bytes());
        for (act, count) in target {
            bytes.extend_from_slice(&(act.policy_index() as u16).to_le_bytes());
            bytes.extend_from_slice(&count.to_le_bytes());
        }
        board = board.advance(played);
    }
    let score = board.outcome().unwrap() as i8;
    let black = if board.to_move() == Player::Black {
        score
    } else {
        -score
    };
    bytes[8..10].copy_from_slice(&board.ply().to_le_bytes());
    bytes[10] = (black + 1) as u8;
    bytes
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "ataxx_selfplay FILE START_ID GAMES VISITS WORKERS [MODEL]";
    let path = args.next().ok_or(usage)?;
    let start: u64 = args.next().ok_or(usage)?.parse()?;
    let games: usize = args.next().ok_or(usage)?.parse()?;
    let visits: u32 = args.next().ok_or(usage)?.parse()?;
    let workers: usize = args.next().ok_or(usage)?.parse()?;
    let path_model = args.next();
    if games == 0
        || visits == 0
        || workers == 0
        || args.next().is_some()
        || start
            .checked_add(games as u64)
            .is_none_or(|n| n > i64::MAX as u64)
    {
        return Err(usage.into());
    }
    let evaluator = match path_model {
        Some(file) => Evaluator::load(&std::fs::read(file)?)?,
        None => Evaluator::default(),
    };
    selfplay::generate(path, b"CPAX01\0\0", start, games, workers, |id| {
        game(id, visits, &evaluator)
    })?;
    Ok(())
}
