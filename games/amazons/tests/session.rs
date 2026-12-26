use crystaply_amazons::{Action, Board, Square, Turn};
use crystaply_engine::{Game, PolicySession, Puct, Reuse, Simulations::New, policy_search};
use std::time::Duration;

fn turn(from: u8, to: u8) -> [Action; 2] {
    let sq = |i: u8| Square::new(i % 8, i / 8).unwrap();
    [
        Action::Move {
            from: sq(from),
            to: sq(to),
        },
        Action::Shoot { to: sq(from) },
    ]
}

fn follow(board: Board, actions: &[Action]) -> Board {
    actions.iter().enumerate().fold(board, |b, (i, &a)| {
        let next = b.after(a).unwrap();
        assert_eq!(b.to_move() == next.to_move(), i % 2 == 0);
        next
    })
}

// Give a selected history enough visits to exercise every handoff.
fn scripted(root: Board, path: &[Action]) -> impl Fn(&Board, &mut [(Action, f32)]) -> f32 {
    let mut b = root;
    let mut steps = Vec::new();
    for &a in path {
        steps.push((b, a));
        b = b.after(a).unwrap();
    }
    move |p, moves| {
        for (a, prior) in moves {
            if steps.contains(&(*p, *a)) {
                *prior = 30.;
            }
        }
        0.25
    }
}

#[test]
fn consecutive_self_play_decisions_keep_the_correct_perspective() {
    let root = Board::default();
    let path = turn(2, 0);
    let cfg = Puct::default();
    let mut session = PolicySession::new(cfg, scripted(root, &path));
    session.search_decision(root, None, 8).unwrap();
    let mut board = root;
    for action in path {
        board = board.after(action).unwrap();
        let resumed = session.search_decision(board, Some(action), 12).unwrap();
        assert_eq!(resumed.reuse, Reuse::Hit);
        assert!(resumed.inherited > 1);
        assert_eq!(resumed.simulations + resumed.inherited - 1, 12);
        let cold = policy_search(board, Duration::MAX, 12, cfg, scripted(root, &path)).unwrap();
        assert_eq!(resumed.result.root.value, cold.root.value);
        assert_eq!(resumed.result.root.actions, cold.root.actions);
        assert_eq!(resumed.result.path, cold.path);
    }
}

#[test]
fn both_shots_are_part_of_the_path_and_the_root_keeps_its_sign() {
    let root = Board::default();
    let path = [turn(2, 0), turn(58, 56)].concat();
    let board = follow(root, &path);
    for count in [4, 32] {
        let cfg = Puct::default();
        let mut session = PolicySession::new(cfg, scripted(root, &path));
        session
            .search(root, &[], Duration::MAX, New(count))
            .unwrap();
        let hit = session.search(board, &path, Duration::MAX, New(8)).unwrap();
        assert_eq!(hit.reuse, Reuse::Hit);
        assert_eq!(hit.inherited == 1, count == 4);
        let cold = policy_search(
            board,
            Duration::MAX,
            hit.inherited - 1 + 8,
            cfg,
            scripted(root, &path),
        )
        .unwrap();
        assert_eq!(hit.result.root.actions, cold.root.actions);
        assert_eq!(hit.result.path, cold.path);
        assert_eq!(hit.result.root.value, cold.root.value);
    }
    let mut session = PolicySession::new(Puct::default(), scripted(root, &path));
    session.search(root, &[], Duration::MAX, New(4)).unwrap();
    let mut alternate = path.clone();
    alternate[3] = Action::Shoot {
        to: Square::new(1, 7).unwrap(),
    };
    let resumed = session
        .search(follow(root, &alternate), &alternate, Duration::MAX, New(1))
        .unwrap();
    assert_eq!(resumed.reuse, Reuse::Unexpanded);
    let zero = session.search(root, &path, Duration::ZERO, New(1)).unwrap();
    assert_eq!(zero.reuse, Reuse::Deadline);
    assert!(
        root.play(Turn::try_from(zero.result.path.as_slice()).unwrap())
            .is_some()
    );
}

#[test]
fn a_proof_after_handoff_cannot_supply_a_move_without_edges() {
    let root = Board::from_planes(
        0x0000_2000_0000_8081,
        0x0e20_0000_0000_0000,
        0x81df_9ffe_ffff_7e78,
        None,
    )
    .unwrap();
    let path = [turn(45, 46), turn(53, 60)].concat();
    let board = follow(root, &path);
    let mut session = PolicySession::new(Puct::default(), scripted(root, &path));
    session.search(root, &[], Duration::MAX, New(200)).unwrap();
    let resumed = session
        .search(board, &path, Duration::MAX, New(200))
        .unwrap();
    assert_eq!(resumed.reuse, Reuse::SolvedLeaf);
    assert_eq!(resumed.result.solved, 1);
    assert_ne!(resumed.result.path, turn(0, 1));
    assert!(
        board
            .play(Turn::try_from(resumed.result.path.as_slice()).unwrap())
            .is_some()
    );
}
