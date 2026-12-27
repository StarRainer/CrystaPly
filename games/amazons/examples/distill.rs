//! Stream complete self-play games and search distributions into a local shard.
use crystaply_amazons::{Action, Board, Square, neural::load_model};
use crystaply_engine::{Game, Outcome, TreePosition, Uct, tree_policy};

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

fn encode(
    bytes: &mut Vec<u8>,
    board: Board,
    id: u64,
    played: Action,
    target: &SearchTarget<Action>,
) -> usize {
    let (a, b, obstacles, shooter) = board.planes();
    for bits in [id, a, b, obstacles] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    bytes.push(shooter.map(Square::index).unwrap_or(64));
    let offset = bytes.len();
    bytes.push(0);
    bytes.extend_from_slice(&(played.policy_index() as u16).to_le_bytes());
    target.write_header(bytes, |a| a.policy_index() as u16);
    for &(action, visits) in &target.root.actions {
        let (src, dst) = action.policy_indices();
        bytes.extend_from_slice(&[src, dst]);
        bytes.extend_from_slice(&visits.to_le_bytes());
    }
    offset
}

// Amazons uses two decisions per turn. A shot costs half a move.
fn budget(sampling: Sampling, ply: usize, visits: u32, rng: &mut u64) -> u32 {
    let base = if ply.is_multiple_of(2) {
        visits
    } else {
        (visits / 2).max(1)
    };
    sampling.budget(ply / 2, base, rng)
}

struct Match {
    id: u64,
    board: Board,
    data: Vec<u8>,
    positions: Vec<(usize, <Board as Game>::Player)>,
    ply: usize,
    rng: u64,
    teacher_seed: u64,
    visits: u32,
    sampling: Sampling,
}

impl Match {
    fn new(id: u64, visits: u32, sampling: Sampling) -> Self {
        let mut rng = id.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(31);
        let opening = (next(&mut rng) >> 61) as usize * 2;
        let mut board = Board::default();
        let mut ply = 0;
        while ply < opening && board.legal_actions().next().is_some() {
            let action = board.sample(next(&mut rng)).unwrap();
            board = board.advance(action);
            ply += 1;
        }
        Self {
            id,
            board,
            data: Vec::new(),
            positions: Vec::new(),
            ply,
            rng,
            teacher_seed: 0,
            visits,
            sampling,
        }
    }
}

impl Task<Board> for Match {
    type Played = Action;

    fn root_policy(&self) -> crystaply_engine::RootPolicy {
        self.sampling.policy(self.id, self.ply)
    }

    fn next(&mut self) -> Option<(Board, u32)> {
        self.board.legal_actions().next()?;
        let visits = budget(self.sampling, self.ply, self.visits, &mut self.rng);
        // The original UCT and neural generators consume this seed alike.
        self.teacher_seed = next(&mut self.rng);
        Some((self.board, visits))
    }

    fn accept(&mut self, target: SearchTarget<Action>, _: std::time::Duration) -> Action {
        // The sampling schedule still runs for a forced winning move.
        let turn = self.ply / 2;
        let action = if self.sampling.gumbel.is_some() {
            target.best_action
        } else if target.proof == Some(Outcome::Win) {
            self.sampling
                .select(turn, &[(target.best_action, 1)], &mut self.rng)
        } else {
            self.sampling
                .select(turn, &target.root.actions, &mut self.rng)
        };
        let offset = encode(&mut self.data, self.board, self.id, action, &target);
        self.positions.push((offset, self.board.to_move()));
        self.board = self.board.advance(action);
        self.ply += 1;
        action
    }
}

impl Episode<Board> for Match {
    fn finish(mut self) -> Vec<u8> {
        assert!(self.board.legal_actions().next().is_none());
        for (at, side) in self.positions {
            self.data[at] = u8::from(self.board.to_move() != side);
        }
        self.data
    }
}

fn uct_game(id: u64, visits: u32, sampling: Sampling) -> Vec<u8> {
    let mut game = Match::new(id, visits, sampling);
    while let Some((board, budget)) = game.next() {
        let root = tree_policy(board, budget, Uct::default(), game.teacher_seed).unwrap();
        let best_action = root.actions.iter().max_by_key(|entry| entry.1).unwrap().0;
        game.accept(
            SearchTarget {
                policy: None,
                root,
                best_action,
                proof: None,
                capacity_limited: false,
                budget,
            },
            std::time::Duration::ZERO,
        );
    }
    game.finish()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = selfplay::Options::parse(
        "distill FILE START_ID GAMES VISITS WORKERS [MODEL] [--reuse-tree] [--eval-cache ENTRIES] [--deepen BEFORE ONE_IN FACTOR] [--gumbel CANDIDATES | --root-noise WEIGHT TOTAL] [--forced-playouts K] [--temperature TURN EARLY LATE | --sharpen AFTER ONE_IN]",
    )?;
    let magic = if options.sampling.extended() {
        b"CPAZ03\0\0"
    } else {
        b"CPAZ02\0\0"
    };
    if let Some(bytes) = &options.model {
        let model = load_model(bytes)?;
        if options.batched() {
            return options.generate_batches(
                magic,
                layout::layout(bytes),
                |b, a| model.evaluate(b, a),
                |rows| model.evaluate_batch(rows),
                Match::new,
            );
        }
        return options.generate_puct(magic, |b, a| model.evaluate(b, a), Match::new);
    }
    if options.reuse_tree || options.eval_cache != 0 {
        return Err("Amazons reuse requires a PUCT model".into());
    }
    selfplay::generate(
        options.path,
        magic,
        options.start,
        options.games,
        options.workers,
        |id| uct_game(id, options.visits, options.sampling),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use selfplay::choose;

    #[test]
    fn default_schedule_keeps_budget_and_rng_stream() {
        let mut rng = 13;
        for (ply, n) in [9, 4, 9, 4].into_iter().enumerate() {
            assert_eq!(budget(Sampling::default(), ply, 9, &mut rng), n);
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
            ..Sampling::default()
        };
        let counts = [0, 1, 2, 3].map(|ply| budget(schedule, ply, 5, &mut rng));
        assert_eq!(counts, [15, 6, 5, 2]);
        let mut actions: Vec<_> = Board::default().legal_actions().map(|a| (a, 1)).collect();
        actions[0].1 = 2;
        let original = actions.clone();
        let best = (0..128)
            .filter(|_| schedule.select(1, &actions, &mut rng) == actions[0].0)
            .count();
        assert!((90..128).contains(&best));
        assert_eq!(actions, original);
    }
}
