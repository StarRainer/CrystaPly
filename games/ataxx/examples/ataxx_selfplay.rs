//! Generate complete Ataxx games. The reader can reconstruct every legal
//! mask, including circular-move bans, without trusting stored bitboards.
use crystaply_ataxx::{Action, Board, Player, neural::Evaluator};
use crystaply_engine::{Game, TreePosition};

#[path = "../../../training/selfplay.rs"]
mod selfplay;
use selfplay::{
    Episode, Sampling,
    batch::{Task, wire::Layout},
    next,
    targets::SearchTarget,
};
#[path = "support/layout.rs"]
mod layout;
#[path = "support/record.rs"]
mod record;

struct Match {
    id: u64,
    board: Board,
    data: Vec<u8>,
    rng: u64,
    visits: u32,
    sampling: Sampling,
}

impl Match {
    fn new(id: u64, visits: u32, sampling: Sampling) -> Self {
        let mut rng = id.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(31);
        let opening = (next(&mut rng) >> 61) as u16;
        let mut board = Board::default();
        let mut data = id.to_le_bytes().to_vec();
        data.extend_from_slice(&[0; 3]);
        while board.ply() < opening && board.outcome().is_none() {
            let played = board.sample(next(&mut rng)).unwrap();
            data.extend_from_slice(&(played.policy_index() as u16).to_le_bytes());
            data.extend_from_slice(&0u16.to_le_bytes());
            board = board.advance(played);
        }
        Self {
            id,
            board,
            data,
            rng,
            visits,
            sampling,
        }
    }
}

impl Task<Board> for Match {
    type Played = Action;

    fn root_policy(&self) -> crystaply_engine::RootPolicy {
        self.sampling.policy(self.id, usize::from(self.board.ply()))
    }

    fn next(&mut self) -> Option<(Board, u32)> {
        if self.board.outcome().is_some() {
            return None;
        }
        let budget =
            self.sampling
                .budget(usize::from(self.board.ply()), self.visits, &mut self.rng);
        Some((self.board.clone(), budget))
    }

    fn accept(&mut self, target: SearchTarget<Action>, _: std::time::Duration) -> Action {
        // Proven Ataxx moves consume no sampling randomness.
        let played = if self.sampling.gumbel.is_some() || target.proof.is_some() {
            target.best_action
        } else {
            self.sampling.select(
                usize::from(self.board.ply()),
                &target.root.actions,
                &mut self.rng,
            )
        };
        record::searched(&mut self.data, played, &target);
        self.board = self.board.advance(played);
        played
    }
}

impl Episode<Board> for Match {
    fn max_record_bytes(max_actions: usize, bytes_per_action: usize) -> usize {
        // Game ID, ply count and final score precede the move records.
        11 + record::max_moves_bytes(max_actions, bytes_per_action)
    }

    fn finish(mut self) -> Vec<u8> {
        let score = self.board.outcome().expect("finished game") as i8;
        let black = if self.board.to_move() == Player::Black {
            score
        } else {
            -score
        };
        self.data[8..10].copy_from_slice(&self.board.ply().to_le_bytes());
        self.data[10] = (black + 1) as u8;
        self.data
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = selfplay::Options::parse(
        "ataxx_selfplay FILE START_ID GAMES VISITS WORKERS MODEL [--reuse-tree] [--eval-cache ENTRIES] [--deepen BEFORE ONE_IN FACTOR] [--gumbel CANDIDATES | --root-noise WEIGHT TOTAL] [--forced-playouts K] [--temperature TURN EARLY LATE | --sharpen AFTER ONE_IN]",
    )?;
    let evaluator = Evaluator::load(&options.model)?;
    let magic = if options.sampling.extended() {
        b"CPAX03\0\0"
    } else {
        b"CPAX02\0\0"
    };
    if options.batched() {
        return options.generate_batches(
            magic,
            layout::layout(&options.model),
            |b, a| evaluator.evaluate(b, a),
            |rows| evaluator.evaluate_batch(rows),
            Match::new,
        );
    }
    options.generate_puct(magic, |b, a| evaluator.evaluate(b, a), Match::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_bounds_match_python_generation_windows() {
        let max_actions = layout::layout(b"CPAXNET1").max_actions;
        assert_eq!(Match::max_record_bytes(max_actions, 6), 987_674);
        assert_eq!(Match::max_record_bytes(max_actions, 10), 1_642_106);
    }

    #[test]
    fn ataxx_turns_have_one_decision_and_retain_the_full_target() {
        let args = "net.bin --sharpen 1 4 --deepen 1 1 3"
            .split_whitespace()
            .map(str::to_owned);
        let (path, schedule) = Sampling::parse(args, 2, "usage").unwrap();
        assert_eq!(path, "net.bin");
        // ID zero starts with search on the first turn.
        let data = selfplay::play_puct(
            Match::new(0, 2, schedule),
            |_, _| 0.0,
            false,
            0,
            &mut selfplay::SearchStats::default(),
        );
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
            "",
            "--deepen 1 1 2",
            "net.bin --deepen 3 0 1",
            "net.bin --deepen 1 1 4294967295",
            "net.bin --sharpen 2 0",
            "net.bin --sharpen 2 3 --sharpen 2 3",
            "a.bin b.bin",
        ] {
            assert!(
                Sampling::parse(invalid.split_whitespace().map(str::to_owned), 2, "usage").is_err()
            );
        }
    }
}
