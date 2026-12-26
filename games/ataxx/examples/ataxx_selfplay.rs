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

struct Match {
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
            board,
            data,
            rng,
            visits,
            sampling,
        }
    }
}

impl Task<Board> for Match {
    fn next(&mut self) -> Option<(Board, u32)> {
        if self.board.outcome().is_some() {
            return None;
        }
        let budget =
            self.sampling
                .budget(usize::from(self.board.ply()), self.visits, &mut self.rng);
        Some((self.board.clone(), budget))
    }

    fn accept(&mut self, target: SearchTarget<Action>, _: std::time::Duration) {
        // Proven Ataxx moves consume no sampling randomness.
        let played = if target.proof.is_some() {
            target.best_action
        } else {
            self.sampling.select(
                usize::from(self.board.ply()),
                &target.root.actions,
                &mut self.rng,
            )
        };
        self.data
            .extend_from_slice(&(played.policy_index() as u16).to_le_bytes());
        target.write_header(&mut self.data, |a| a.policy_index() as u16);
        for (act, count) in target.root.actions {
            self.data
                .extend_from_slice(&(act.policy_index() as u16).to_le_bytes());
            self.data.extend_from_slice(&count.to_le_bytes());
        }
        self.board = self.board.advance(played);
    }
}

impl Episode<Board> for Match {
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

fn game(id: u64, visits: u32, eval: &Evaluator, sampling: Sampling) -> Vec<u8> {
    let mut game = Match::new(id, visits, sampling);
    while let Some((board, budget)) = game.next() {
        let target = SearchTarget::search(board, budget, |b, a| eval.evaluate(b, a));
        game.accept(target, std::time::Duration::ZERO);
    }
    game.finish()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = selfplay::Options::parse(
        "ataxx_selfplay FILE START_ID GAMES VISITS WORKERS [MODEL] [--deepen BEFORE ONE_IN FACTOR] [--sharpen AFTER ONE_IN]",
    )?;
    let evaluator = match &options.model {
        Some(bytes) => Evaluator::load(bytes)?,
        None => Evaluator::default(),
    };
    let magic = b"CPAX02\0\0";
    if options.batched() {
        return options.generate_batches(
            magic,
            layout::layout(options.model.as_deref().unwrap()),
            |b, a| evaluator.evaluate(b, a),
            Match::new,
        );
    }
    selfplay::generate(
        options.path,
        magic,
        options.start,
        options.games,
        options.workers,
        |id| game(id, options.visits, &evaluator, options.sampling),
    )?;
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
