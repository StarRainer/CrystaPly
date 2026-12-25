use crystaply_engine::{Game, Puct, TreePosition, Uct, policy_search, tree_policy, tree_search};
use std::time::Duration;

// A wins only by choosing action 1 twice. Otherwise B has one winning reply.
#[derive(Clone, Copy)]
enum Split {
    Start,
    First(u8),
    Reply,
    Lost(bool),
}

impl Game for Split {
    type Player = bool;
    type Action = u8;
    fn to_move(&self) -> bool {
        match self {
            Self::Start | Self::First(_) => false,
            Self::Reply => true,
            Self::Lost(player) => *player,
        }
    }
    fn legal_actions(&self) -> impl Iterator<Item = u8> {
        0..match self {
            Self::Lost(_) => 0,
            Self::Reply => 1,
            _ => 2,
        }
    }
    fn after(&self, action: u8) -> Option<Self> {
        self.legal_actions()
            .any(|m| m == action)
            .then(|| self.advance(action))
    }
}

impl TreePosition for Split {
    fn value(&self) -> f32 {
        if matches!(self, Self::Lost(_)) {
            -1.0
        } else {
            0.0
        }
    }
    fn advance(&self, action: u8) -> Self {
        match self {
            Self::Start => Self::First(action),
            Self::First(1) if action == 1 => Self::Lost(true),
            Self::First(_) => Self::Reply,
            Self::Reply => Self::Lost(false),
            Self::Lost(_) => unreachable!(),
        }
    }
}

#[test]
fn consecutive_actions_have_the_same_perspective() {
    for expand_after in [1, 4] {
        let options = Uct {
            expand_after,
            ..Uct::default()
        };
        let path = tree_search(Split::Start, Duration::from_secs(2), 1000, options);
        assert_eq!(path, [1, 1]);
    }
}

#[test]
fn zero_budget_finishes_a_turn_and_terminal_has_no_moves() {
    let run = |state| tree_search(state, Duration::ZERO, 0, Uct::default());
    assert_eq!(run(Split::Start), [0, 0]);
    assert_eq!(run(Split::Reply), [0]);
    assert!(run(Split::Lost(true)).is_empty());
}

#[test]
fn search_targets_preserve_legal_order_and_visit_count() {
    let run = || tree_policy(Split::Start, 1000, Uct::default(), 123).unwrap();
    let target = run();
    assert_eq!(target.actions, run().actions);
    assert_eq!(target.actions[0].0, 0);
    assert_eq!(target.actions[1].0, 1);
    assert_eq!(target.actions.iter().map(|e| e.1).sum::<u32>(), 1000);
    assert!(target.actions[1].1 > target.actions[0].1);
    assert!(target.value > 0.0);
    assert!(tree_policy(Split::Start, 0, Uct::default(), 123).is_none());
    assert!(tree_policy(Split::Lost(false), 10, Uct::default(), 123).is_none());
}

#[test]
fn policy_proofs_respect_handoffs_and_consecutive_actions() {
    let run = |s| {
        policy_search(s, Duration::MAX, 100, Puct::default(), |_, pairs| {
            assert!(!pairs.is_empty());
            pairs[0].1 = 1.0;
            0.0
        })
    };
    let win = run(Split::Start).unwrap();
    assert_eq!(win.path, [1, 1]);
    assert_eq!((win.solved, win.root.value), (1, 1.0));
    let loss = run(Split::First(0)).unwrap();
    assert_eq!((loss.solved, loss.root.value), (-1, -1.0));
    assert_eq!(run(Split::Reply).unwrap().solved, 1);
    assert!(run(Split::Lost(false)).is_none());
}

#[test]
fn policy_prior_guides_first_visit_and_zero_budget_skips_inference() {
    let r = policy_search(
        Split::Start,
        Duration::MAX,
        1,
        Puct::default(),
        |_, scores| {
            scores[1].1 = 1.0;
            0.6
        },
    )
    .unwrap();
    assert_eq!(r.path, [1, 1]);
    assert_eq!(r.root.actions, [(0, 0), (1, 1)]);
    assert_eq!(r.root.value, 0.6);
    let fallback = policy_search(
        Split::Start,
        Duration::ZERO,
        10,
        Puct::default(),
        |_, _| panic!(),
    );
    assert_eq!(fallback.unwrap().path, [0, 0]);
}
