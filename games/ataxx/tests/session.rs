use crystaply_ataxx::{Action, Board, Square};
use crystaply_engine::{
    Game, PolicySession, Puct, Reuse, Simulations::*, TreePosition, policy_search,
};
use std::time::Duration;
const MAX: Duration = Duration::MAX;

fn step(from: u8, to: u8) -> Action {
    let square = |id: u8| Square::new(id % 7, id / 7).unwrap();
    Action::from_squares(square(from), square(to)).unwrap()
}

fn play(history: &[Action]) -> Board {
    history
        .iter()
        .fold(Board::default(), |b, &a| b.after(a).unwrap())
}

fn neutral(_: &Board, _: &mut [(Action, f32)]) -> f32 {
    0.0
}

#[test]
fn nonprincipal_continuation_matches_a_cold_search_in_original_order() {
    let cfg = Puct::default();
    for count in [300, 1200] {
        let mut session = PolicySession::new(cfg, neutral);
        let start = session
            .search(Board::default(), &[], MAX, New(count))
            .unwrap();
        assert_eq!(start.reuse, Reuse::First);
        let a = Board::default()
            .legal_actions()
            .find(|&a| a != start.result.path[0])
            .unwrap();
        let b = play(&[a]).legal_actions().next().unwrap();
        let board = play(&[a, b]);
        let resumed = session
            .search(board.clone(), &[a, b], MAX, New(32))
            .unwrap();
        assert_eq!(resumed.reuse, Reuse::Hit);
        assert!(resumed.inherited > 0);
        assert_eq!(resumed.simulations, 32);
        assert_eq!(resumed.evaluations, 32);
        let cold = policy_search(board, MAX, resumed.inherited - 1 + 32, cfg, neutral).unwrap();
        assert_eq!(resumed.result.path, cold.path);
        assert_eq!(resumed.result.root.actions, cold.root.actions);
        assert_eq!(resumed.result.root.value, cold.root.value);
        assert_eq!(resumed.result.solved, cold.solved);
    }
}

#[test]
fn same_stones_and_turn_with_different_bans_discard_the_tree() {
    let a = [step(0, 2), step(6, 4), step(2, 0), step(4, 6)];
    let b = [step(0, 14), step(6, 20), step(14, 0), step(20, 6)];
    let (first, second) = (play(&a), play(&b));
    assert_eq!(first.planes(), second.planes());
    assert_eq!(first.to_move(), second.to_move());
    assert_eq!(first.ply(), second.ply());
    assert!(first.after(a[0]).is_none());
    assert!(second.after(a[0]).is_some());
    let mut session =
        PolicySession::new(Puct::default(), |p: &Board, moves: &mut [(Action, f32)]| {
            for (m, v) in moves {
                if a.get(p.ply() as usize) == Some(m) {
                    *v = 20.;
                }
            }
            0.
        });
    session.search(play(&a[..2]), &[], MAX, New(8)).unwrap();
    let cold = session
        .search(second.clone(), &a[2..], MAX, New(4))
        .unwrap();
    assert_eq!(cold.reuse, Reuse::Mismatch);
    session.search_decision(play(&a[..3]), None, 8).unwrap();
    let cold = session.search_decision(second, Some(a[3]), 4).unwrap();
    assert_eq!(cold.reuse, Reuse::Mismatch);
    assert_eq!(cold.inherited, 0);
    assert_eq!(cold.evaluations, 5);
}

#[test]
fn self_play_follows_the_sampled_move_even_when_it_is_not_best() {
    let cfg = Puct::default();
    let mut session = PolicySession::new(cfg, neutral);
    let start = session.search_decision(Board::default(), None, 64).unwrap();
    let &(action, count) = start
        .result
        .root
        .actions
        .iter()
        .find(|&&(a, n)| a != start.result.path[0] && n > 1)
        .unwrap();
    let board = play(&[action]);
    let hit = session
        .search_decision(board.clone(), Some(action), 16)
        .unwrap();
    assert_eq!((hit.reuse, hit.inherited), (Reuse::Hit, count));
    assert_eq!(hit.simulations + count - 1, 16);
    let cold = policy_search(board, MAX, 16, cfg, neutral).unwrap();
    assert_eq!(hit.result.root.actions, cold.root.actions);
    assert_eq!(hit.result.root.value, cold.root.value);
    assert_eq!(hit.result.path, cold.path);
}

#[test]
fn fixed_total_counts_only_inherited_child_visits() {
    let mut session = PolicySession::new(Puct::default(), neutral);
    session
        .search(Board::default(), &[], MAX, New(1500))
        .unwrap();
    let a = Board::default().legal_actions().next().unwrap();
    let b = Board::default().advance(a).legal_actions().next().unwrap();
    let hit = session
        .search(play(&[a, b]), &[a, b], MAX, Total(16))
        .unwrap();
    assert_eq!(hit.reuse, Reuse::Hit);
    assert_eq!(hit.simulations + hit.inherited - 1, 16);
    assert_eq!(hit.result.root.actions.iter().map(|r| r.1).sum::<u32>(), 16);
}
