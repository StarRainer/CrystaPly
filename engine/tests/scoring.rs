use crystaply_engine::{Game, Outcome, Puct, TreePosition, Uct, policy_search, tree_policy};
use std::time::Duration;

// A scored game whose last player can win, lose or draw after a handoff.
#[derive(Clone)]
struct Scored(Vec<Outcome>, Option<Outcome>);

impl Game for Scored {
    type Player = bool;
    type Action = usize;

    fn to_move(&self) -> bool {
        self.1.is_some()
    }

    fn legal_actions(&self) -> impl Iterator<Item = usize> {
        0..self.0.len()
    }

    fn after(&self, action: usize) -> Option<Self> {
        Some(Self(vec![], Some(*self.0.get(action)?)))
    }
}

impl TreePosition for Scored {
    fn advance(&self, action: usize) -> Self {
        self.after(action).unwrap()
    }

    fn value(&self) -> f32 {
        self.1.map_or(0.0, |score| score as i8 as f32)
    }

    fn no_moves(&self) -> Outcome {
        self.1.unwrap()
    }
}

#[test]
fn policy_distinguishes_draws_from_unknown_and_avoids_a_loss() {
    use Outcome::*;
    let run = |children, n| {
        policy_search(
            Scored(children, None),
            Duration::MAX,
            n,
            Puct::default(),
            |board, _| {
                assert!(board.1.is_none(), "terminal positions must skip inference");
                0.0
            },
        )
        .unwrap()
    };
    let pending = run(vec![Draw, Loss], 1);
    assert_eq!(pending.solved, 0);
    assert!(!pending.proven_draw);
    let win = run(vec![Draw, Loss], 10);
    assert_eq!((win.solved, win.path), (1, vec![1]));
    let draw = run(vec![Win, Draw], 10);
    assert!(draw.proven_draw);
    assert_eq!((draw.root.value, draw.path), (0.0, vec![1]));
    assert_eq!(run(vec![Win], 10).solved, -1);
}

#[test]
fn uct_keeps_terminal_scores_on_revisits() {
    for score in [Outcome::Loss, Outcome::Draw, Outcome::Win] {
        let result = tree_policy(Scored(vec![score], None), 8, Uct::default(), 1).unwrap();
        assert_eq!(result.value, -(score as i8 as f32));
    }
}
