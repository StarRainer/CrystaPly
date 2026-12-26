//! Generate complete Ataxx games. The reader can reconstruct every legal
//! mask, including circular-move bans, without trusting stored bitboards.
use crystaply_ataxx::{Board, Player, neural::Evaluator};
use crystaply_engine::{Game, Puct, TreePosition, policy_search};
use std::time::Duration;

#[path = "../../../training/selfplay.rs"]
mod selfplay;
use selfplay::{Sampling, next, targets::SearchTarget};

fn game(id: u64, visits: u32, eval: &Evaluator, sampling: Sampling) -> Vec<u8> {
    let mut rng = id.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(31);
    let opening = (next(&mut rng) >> 61) as u16;
    let mut board = Board::default();
    let mut bytes = id.to_le_bytes().to_vec();
    bytes.extend_from_slice(&[0; 3]);
    while board.outcome().is_none() {
        let (played, target) = if board.ply() < opening {
            (board.sample(next(&mut rng)).unwrap(), None)
        } else {
            let turn = usize::from(board.ply());
            let budget = sampling.budget(turn, visits, &mut rng);
            let result = policy_search(
                board.clone(),
                Duration::MAX,
                budget,
                Puct::default(),
                |b, a| eval.evaluate(b, a),
            )
            .expect("nonterminal board");
            let target = SearchTarget::from_policy(result, budget);
            let played = if target.proof.is_some() {
                target.best_action
            } else {
                sampling.select(turn, &target.root.actions, &mut rng)
            };
            (played, Some(target))
        };
        bytes.extend_from_slice(&(played.policy_index() as u16).to_le_bytes());
        if let Some(target) = target {
            target.write_header(&mut bytes, |a| a.policy_index() as u16);
            for (act, count) in target.root.actions {
                bytes.extend_from_slice(&(act.policy_index() as u16).to_le_bytes());
                bytes.extend_from_slice(&count.to_le_bytes());
            }
        } else {
            bytes.extend_from_slice(&0_u16.to_le_bytes());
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
    let usage = "ataxx_selfplay FILE START_ID GAMES VISITS WORKERS [MODEL] \
                 [--deepen BEFORE ONE_IN FACTOR] [--sharpen AFTER ONE_IN]";
    let path = args.next().ok_or(usage)?;
    let start: u64 = args.next().ok_or(usage)?.parse()?;
    let games: usize = args.next().ok_or(usage)?.parse()?;
    let visits: u32 = args.next().ok_or(usage)?.parse()?;
    let workers: usize = args.next().ok_or(usage)?.parse()?;
    let (path_model, sampling) = Sampling::parse(args, visits, usage)?;
    if games == 0
        || visits == 0
        || workers == 0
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
    selfplay::generate(path, b"CPAX02\0\0", start, games, workers, |id| {
        game(id, visits, &evaluator, sampling)
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ataxx_turns_have_one_decision_and_retain_the_full_target() {
        let args = "net.bin --sharpen 1 4 --deepen 1 1 3"
            .split_whitespace()
            .map(str::to_owned);
        let (path, schedule) = Sampling::parse(args, 2, "usage").unwrap();
        assert_eq!(path.as_deref(), Some("net.bin"));
        // ID zero starts with search on the first turn.
        let data = game(0, 2, &Evaluator::default(), schedule);
        let mut tail = &data[11..];
        for ply in 0..u16::from_le_bytes([data[8], data[9]]) {
            let len = u16::from_le_bytes([tail[2], tail[3]]) as usize;
            let budget = u32::from_le_bytes(tail[8..12].try_into().unwrap());
            assert_eq!(budget, if ply == 0 { 6 } else { 2 });
            let visits = tail[15..15 + 6 * len]
                .chunks_exact(6)
                .map(|entry| u32::from_le_bytes(entry[2..].try_into().unwrap()))
                .sum::<u32>();
            if ply == 0 {
                assert_eq!((len, visits), (16, 6));
            } else {
                assert!((1..=2).contains(&visits));
            }
            tail = &tail[15 + 6 * len..];
        }
        assert!(tail.is_empty());
    }

    #[test]
    fn reject_invalid_and_duplicate_schedules() {
        for invalid in [
            "--deepen 3 0 1",
            "--deepen 1 1 4294967295",
            "--sharpen 2 0",
            "--sharpen 2 3 --sharpen 2 3",
            "a.bin b.bin",
        ] {
            assert!(
                Sampling::parse(invalid.split_whitespace().map(str::to_owned), 2, "usage").is_err()
            );
        }
    }
}
