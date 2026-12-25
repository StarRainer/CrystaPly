use crystaply_ataxx::{Action, Board, MAX_PLIES, POLICY_SIZE, Player, Square, Symmetry, Turn};
use crystaply_engine::{Game, Outcome, Puct, TreePosition, policy_search};
use std::{collections::HashSet, time::Duration};

fn square(i: usize) -> Square {
    Square::new((i % 7) as u8, (i / 7) as u8).unwrap()
}

fn perft(board: &Board, depth: u8) -> usize {
    if depth == 1 {
        return board.legal_actions().count();
    }
    board
        .legal_actions()
        .map(|a| perft(&board.advance(a), depth - 1))
        .sum()
}

#[test]
fn opening_perft_counts_distinct_actions() {
    for (depth, count) in [(1, 16), (2, 256), (3, 6460), (4, 155888)] {
        assert_eq!(perft(&Board::default(), depth), count);
    }
}

#[test]
fn recorded_turns_retain_both_coordinates() {
    let turn = "0 0 1 1".parse::<Turn>().unwrap();
    assert_eq!(turn.to_string(), "0 0 1 1");
    for line in ["0 1 1", "0 0 1 1 0", "0 0 1 7", "-1 0 0 0"] {
        assert!(line.parse::<Turn>().is_err());
    }
    let wrong = "1 0 1 1".parse::<Turn>().unwrap();
    assert!(Board::default().play(wrong.from, wrong.to).is_none());
}

#[test]
fn clone_origins_are_checked_but_the_result_is_canonical() {
    let start = Board::default();
    assert!(Square::new(255, 0).is_none());
    for (from, to) in [(1, 2), (6, 5), (0, 0), (0, 3), (0, 6)] {
        assert!(start.play(square(from), square(to)).is_none());
    }
    let b = start
        .play(square(0), square(1))
        .unwrap()
        .play(square(6), square(5))
        .unwrap();
    let a = b.play(square(0), square(8)).unwrap();
    assert_eq!(b.play(square(1), square(8)), Some(a));
    assert!(b.play(square(7), square(8)).is_none());
    assert_eq!(
        b.legal_actions()
            .filter(|a| a.destination() == square(8))
            .count(),
        1
    );
    let jumps: Vec<_> = b
        .legal_actions()
        .filter(|a| a.destination() == square(15))
        .collect();
    assert_eq!(jumps.len(), 2);
    assert_ne!(b.advance(jumps[0]), b.advance(jumps[1]));
}

#[test]
fn a_repeated_board_is_legal_but_its_previous_reply_is_not() {
    let mut b = Board::default();
    for (from, to) in [(0, 2), (6, 4), (2, 0), (4, 6)] {
        b = b.play(square(from), square(to)).unwrap();
    }
    assert_eq!(b.planes(), Board::default().planes());
    assert!(b.play(square(0), square(2)).is_none());
    assert!(b.play(square(0), square(1)).is_some());
    for sym in Symmetry::ALL {
        let rotated = b.transformed(sym);
        assert!(
            rotated
                .play(sym.square(square(0)), sym.square(square(2)))
                .is_none()
        );
        assert_eq!(rotated.transformed(sym.inverse()), b);
    }
}

#[test]
fn policy_indices_are_invertible_in_all_eight_orientations() {
    assert_eq!(POLICY_SIZE, 833);
    assert_eq!(
        Symmetry::ALL
            .map(|s| s.square(square(9)))
            .into_iter()
            .collect::<HashSet<_>>()
            .len(),
        8
    );
    let mut valid = 0;
    for index in 0..POLICY_SIZE {
        if let Some(action) = Action::from_policy(index) {
            assert_eq!(action.policy_index(), index);
            valid += 1;
            for sym in Symmetry::ALL {
                let rotated = sym.action(action);
                assert_eq!(Action::from_policy(rotated.policy_index()), Some(rotated));
                assert_eq!(sym.inverse().action(rotated), action);
            }
        }
    }
    assert_eq!(valid, 49 + 4 * 25 + 8 * 30 + 4 * 35);
    assert!(Action::from_policy(POLICY_SIZE).is_none());
    assert!(Action::from_policy(usize::MAX).is_none());
}

#[test]
fn search_uses_the_policy_slot_and_legal_fallback() {
    let b = Board::default();
    let preferred = Action::from_squares(square(0), square(8)).unwrap();
    let result = policy_search(
        b.clone(),
        Duration::MAX,
        1,
        Puct::default(),
        |pos, actions| {
            for (action, logit) in actions {
                if action.policy_index() == preferred.policy_index() {
                    *logit = 3.0;
                }
            }
            pos.value()
        },
    )
    .unwrap();
    assert_eq!(result.path, [preferred]);
    assert_eq!(result.root.actions.len(), 16);
    let fallback = policy_search(
        b.clone(),
        Duration::ZERO,
        0,
        Puct::default(),
        |_, _| panic!(),
    )
    .unwrap();
    assert!(b.after(fallback.path[0]).is_some());
}

// A deliberately independent scalar implementation. Keep every snapshot,
// enumerate all pairs of squares and convert adjacent stones one at a time.
type Cells = [u8; 49];

fn distance(a: usize, b: usize) -> usize {
    (a % 7).abs_diff(b % 7).max((a / 7).abs_diff(b / 7))
}

fn scalar_moves(cells: &Cells, side: u8, history: &[Cells]) -> Vec<(usize, usize)> {
    let mut actions = Vec::new();
    let mut cloned = [false; 49];
    for (from, &stone) in cells.iter().enumerate() {
        if stone != side {
            continue;
        }
        for (to, &cell) in cells.iter().enumerate() {
            if cell != 0 {
                continue;
            }
            match distance(from, to) {
                1 if !cloned[to] => cloned[to] = true,
                2 => {
                    let mut placed = *cells;
                    placed[from] = 0;
                    placed[to] = side;
                    if history
                        .windows(2)
                        .any(|h| h[0] == *history.last().unwrap() && h[1] == placed)
                    {
                        continue;
                    }
                }
                _ => continue,
            }
            actions.push((from, to));
        }
    }
    actions
}

#[test]
fn differential_games_cover_captures_terminals_and_symmetries() {
    let mut seed = 57_u64;
    for game in 0..20 {
        let mut b = Board::default();
        let mut cells = [0; 49];
        cells[0] = 1;
        cells[48] = 1;
        cells[6] = 2;
        cells[42] = 2;
        let mut history = vec![cells];
        for ply in 0..=MAX_PLIES {
            assert_eq!(b.ply(), ply);
            let side = 1 + (ply % 2) as u8;
            let mut counts = [0; 3];
            for (i, &cell) in cells.iter().enumerate() {
                counts[cell as usize] += 1;
                assert_eq!(b.pieces(Player::Black) & (1 << i) != 0, cell == 1);
                assert_eq!(b.pieces(Player::White) & (1 << i) != 0, cell == 2);
            }
            let moves = scalar_moves(&cells, side, &history);
            // Material scoring depends on physical mobility, before repetition bans.
            let mobile = !moves.is_empty() || !scalar_moves(&cells, side, &[]).is_empty();
            let other_mobile = !scalar_moves(&cells, 3 - side, &[]).is_empty();
            if !mobile || !other_mobile || ply == MAX_PLIES {
                let mut us = counts[side as usize];
                let mut them = counts[(3 - side) as usize];
                if !mobile && other_mobile {
                    them += counts[0];
                }
                if !other_mobile && mobile {
                    us += counts[0];
                }
                let expected = if us > them {
                    Outcome::Win
                } else if us < them {
                    Outcome::Loss
                } else {
                    Outcome::Draw
                };
                assert_eq!(b.outcome(), Some(expected));
                assert!(b.legal_actions().next().is_none());
                break;
            }
            if moves.is_empty() {
                assert_eq!(b.final_counts(), None);
                assert_eq!(b.outcome(), Some(Outcome::Loss));
                break;
            }
            assert_eq!(b.outcome(), None);
            let actions: HashSet<_> = moves
                .iter()
                .map(|&(f, t)| Action::from_squares(square(f), square(t)).unwrap())
                .collect();
            assert_eq!(actions.len(), b.legal_actions().count());
            assert_eq!(actions, b.legal_actions().collect());
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let (from, to) = moves[(seed >> 32) as usize % moves.len()];
            let next = b.play(square(from), square(to)).unwrap();
            let sym = Symmetry::ALL[game % 8];
            assert_eq!(
                b.transformed(sym)
                    .play(sym.square(square(from)), sym.square(square(to))),
                Some(next.transformed(sym))
            );
            b = next;
            if distance(from, to) == 2 {
                cells[from] = 0;
            }
            cells[to] = side;
            history.push(cells);
            for (i, cell) in cells.iter_mut().enumerate() {
                if distance(to, i) == 1 && *cell != 0 {
                    *cell = side;
                }
            }
        }
    }
}
