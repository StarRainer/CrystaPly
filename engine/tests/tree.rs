use crystaply_engine::{Game, TreePosition, Uct, tree_policy, tree_search};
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
