use crystaply_engine::{Game, PolicySearch, Puct, RootPolicy, TreePosition, policy_search};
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
fn synchronous_search_rejects_invalid_predictions_before_backup() {
    for (value, logit) in [
        (f32::NAN, 0.0),
        (1.01, 0.0),
        (-1.01, 0.0),
        (1.0, f32::INFINITY),
        (-1.0, f32::NAN),
    ] {
        let failed = std::panic::catch_unwind(|| {
            policy_search(
                Split::Start,
                Duration::MAX,
                1,
                Puct::default(),
                |_, scores| {
                    scores[1].1 = logit;
                    value
                },
            )
        });
        assert!(failed.is_err(), "accepted value={value}, logit={logit}");
    }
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

#[test]
fn overflowing_a_second_decision_finishes_the_turn_without_a_phantom_visit() {
    #[derive(Clone)]
    struct Wide(u8);
    impl Game for Wide {
        type Player = bool;
        type Action = u32;
        fn to_move(&self) -> bool {
            self.0 == 2
        }
        fn legal_actions(&self) -> impl Iterator<Item = u32> {
            0..match self.0 {
                0 => 2,
                1 => u32::from(u16::MAX) + 1,
                _ => 0,
            }
        }
        fn after(&self, action: u32) -> Option<Self> {
            self.legal_actions()
                .any(|a| a == action)
                .then(|| self.advance(action))
        }
    }
    impl TreePosition for Wide {
        fn advance(&self, _: u32) -> Self {
            Self(self.0 + 1)
        }
    }

    for policy in [RootPolicy::default(), RootPolicy::gumbel(2, 7).unwrap()] {
        let mut search = PolicySearch::new(Wide(0), 8, Puct::default())
            .unwrap()
            .with_root_policy(policy);
        assert_eq!(search.request().unwrap().sequence, 0);
        search.reply(0, 0.75, &[0., 1.]).unwrap();
        assert!(search.request().is_none());
        assert!(search.reply(1, 0.0, &[]).is_err());
        let result = search.into_result().unwrap();
        assert!(result.capacity_limited);
        assert_eq!(result.path, [1, 0]);
        assert_eq!(result.root.value, 0.75);
        assert_eq!(result.root.actions, [(0, 0), (1, 0)]);
    }
}

#[test]
fn paused_leaves_are_idempotent_until_an_exact_reply() {
    let mut search = PolicySearch::new(Split::Start, 1, Puct::default()).unwrap();
    assert!(search.reply(0, 0.5, &[0., 1.]).is_err());
    let leaf = search.request().unwrap();
    assert!(matches!(leaf.board, Split::Start));
    assert_eq!(leaf.actions, [(0, 0.0), (1, 0.0)]);
    assert_eq!(leaf.sequence, 0);
    assert!(search.reply(1, 0.5, &[0., 1.]).is_err());
    assert!(search.reply(0, 0.5, &[0.]).is_err());
    assert!(search.reply(0, f32::NAN, &[0., 1.]).is_err());
    assert!(search.reply(0, 1.01, &[0., 1.]).is_err());
    assert!(search.reply(0, 0.5, &[0., f32::INFINITY]).is_err());
    assert_eq!(search.request().unwrap().sequence, 0);
    search.reply(0, 0.5, &[0., 1.]).unwrap();
    assert!(search.reply(0, 0.5, &[0., 1.]).is_err());
    let second = search.request().unwrap();
    assert_eq!(second.sequence, 1);
    assert!(matches!(second.board, Split::First(1)));
    assert!(search.reply(0, 0.5, &[0., 1.]).is_err());
    search.reply(1, 0.0, &[1., 0.]).unwrap();
    assert!(search.request().is_none());
    let result = search.into_result().unwrap();
    assert_eq!(result.root.value, 0.25);
    assert_eq!(result.root.actions, [(0, 0), (1, 1)]);
    assert_eq!(result.path, [1, 0]);
}

#[test]
fn interleaved_roots_preserve_proofs_and_exact_budget() {
    let mut pending = PolicySearch::new(Split::Start, 2, Puct::default()).unwrap();
    assert!(pending.request().is_some());
    assert!(pending.into_result().is_none());
    assert!(PolicySearch::new(Split::Lost(false), 1, Puct::default()).is_none());
    let mut searches: Vec<_> = [
        (Split::Start, 0),
        (Split::Start, 2),
        (Split::First(0), 100),
        (Split::Start, 100),
    ]
    .into_iter()
    .map(|(board, n)| {
        let expected = policy_search(board, Duration::MAX, n, Puct::default(), |_, actions| {
            actions[0].1 = 1.;
            0.125
        })
        .unwrap();
        (
            PolicySearch::new(board, n, Puct::default()).unwrap(),
            expected,
        )
    })
    .collect();
    for _ in 0..16 {
        for (search, _) in searches.iter_mut().rev() {
            if let Some(leaf) = search.request() {
                let sequence = leaf.sequence;
                let mut logits = vec![0.; leaf.actions.len()];
                logits[0] = 1.;
                search.reply(sequence, 0.125, &logits).unwrap();
            }
        }
    }
    for (search, expected) in searches {
        assert!(!search.full());
        let got = search.into_result().unwrap();
        assert_eq!(got.path, expected.path);
        assert_eq!(got.root.actions, expected.root.actions);
        assert_eq!(got.root.value, expected.root.value);
        assert_eq!(got.solved, expected.solved);
        assert_eq!(got.proven_draw, expected.proven_draw);
    }
}
