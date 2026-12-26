use crystaply_amazons::{Action, Board, Player, Square};
use crystaply_engine::{Game, Position, TreePosition};

#[test]
fn snapshots_restore_both_sides_and_pending_shots() {
    let mut board = Board::default();
    for _ in 0..112 {
        let (us, them, walls, shooter) = board.planes();
        assert_eq!(Board::from_planes(us, them, walls, shooter), Some(board));
        let Some(action) = board.legal_actions().next() else {
            break;
        };
        let (src, dst) = action.policy_indices();
        assert_eq!(action.policy_index(), 64 * src as usize + dst as usize);
        board = board.advance(action);
    }
    let (us, them, _, _) = Board::default().planes();
    assert_eq!(Board::from_planes(us, us, 0, None), None);
    assert_eq!(Board::from_planes(us, them, us, None), None);
    assert_eq!(Board::from_planes(us, them, 0, Square::new(0, 0)), None);
    assert_eq!(
        Board::from_planes(us, them, !(us | them), Square::new(2, 0)),
        None
    );
}

#[test]
fn opening_has_60_queen_moves_and_1232_complete_turns() {
    let board = Board::default();
    assert_eq!(board.to_move(), Player::Black);
    assert_eq!(board.legal_actions().count(), 60);
    let mut turns = 0;
    for action in board.legal_actions() {
        let Action::Move { from, .. } = action else {
            panic!("the first action must move a queen");
        };
        let moved = board.after(action).unwrap();
        assert_eq!(moved.to_move(), Player::Black);
        assert!(moved.after(action).is_none());
        let shot = moved.after(Action::Shoot { to: from }).unwrap();
        assert_eq!(shot.to_move(), Player::White);
        turns += moved.legal_actions().count();
    }
    assert_eq!(turns, 1232);
    assert_eq!(board.turns().count(), turns);
    for turn in board.turns() {
        assert_eq!(board.play(turn).unwrap().to_move(), Player::White);
        assert_eq!(board.play(turn), Some(board.play_generated(turn)));
        assert!(board.legal(turn));
    }
    assert_eq!(
        board
            .after(board.legal_actions().next().unwrap())
            .unwrap()
            .turns()
            .count(),
        0
    );
}

#[test]
fn second_turn_matches_the_reference_move_count() {
    let board = Board::default();
    let mut sequences = 0;
    for action in board.legal_actions() {
        let moved = board.after(action).unwrap();
        for shot in moved.legal_actions() {
            let white = moved.after(shot).unwrap();
            for reply in white.legal_actions() {
                sequences += white.after(reply).unwrap().legal_actions().count();
            }
        }
    }
    assert_eq!(sequences, 1_331_198);
}

#[test]
fn sampled_ranks_match_every_legal_action_throughout_a_game() {
    let mut board = Board::default();
    for ply in 0..=112 {
        let moves: Vec<_> = board.legal_actions().collect();
        if moves.is_empty() {
            assert_eq!(board.sample(0), None);
            return;
        }
        for (i, &action) in moves.iter().enumerate() {
            let midpoint = (((2 * i + 1) as u128) << 63) / moves.len() as u128;
            assert_eq!(board.sample(midpoint as u64), Some(action));
        }
        assert_eq!(board.sample(u64::MAX), moves.last().copied());
        let action = moves[(ply * 439 + 13) % moves.len()];
        assert_eq!(board.after(action), Some(board.advance(action)));
        board = board.advance(action);
    }
    panic!("arrows must eventually fill every available square");
}

#[test]
fn invalid_coordinates_wrong_phase_and_blocked_rays_are_rejected() {
    assert!(Square::new(8, 0).is_none());
    assert!(Square::new(0, 255).is_none());
    let board = Board::default();
    let from = Square::new(2, 0).unwrap();
    assert!(board.after(Action::Shoot { to: from }).is_none());
    // The queen on (5, 0) blocks both landing there and moving through it.
    for x in [2, 5, 6, 7] {
        let to = Square::new(x, 0).unwrap();
        assert!(board.after(Action::Move { from, to }).is_none());
    }
}
