use crystaply_engine::{Limits, Position, WIN, search};
use std::time::Duration;

// Remove one or two stones. No legal move loses.
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct Take(u8);

impl Position for Take {
    type Turn = u8;
    fn moves(&self) -> impl Iterator<Item = u8> + '_ {
        1..=self.0.min(2)
    }
    fn play_generated(&self, t: u8) -> Self {
        Self(self.0 - t)
    }
    fn static_score(&self) -> i32 {
        0
    }
}

const FULL: Limits = Limits {
    depth: 16,
    time: None,
    nodes: None,
};

#[test]
fn solves_takeaway_and_stops_at_terminal_positions() {
    assert!(search(&Take(0), FULL).is_none());
    for n in 1..=14 {
        let choice = search(&Take(n), FULL).unwrap();
        if n % 3 == 0 {
            assert_eq!(choice.score, Some(-WIN));
        } else {
            assert_eq!(choice.score, Some(WIN));
            assert_eq!(choice.best, n % 3);
        }
    }
}

#[test]
fn interruption_preserves_complete_iterations() {
    let first = search(&Take(10), Limits { depth: 1, ..FULL }).unwrap();
    let limited = search(
        &Take(10),
        Limits {
            nodes: Some(first.nodes + 1),
            ..FULL
        },
    )
    .unwrap();
    assert_eq!(
        (limited.depth, limited.best, limited.score),
        (1, first.best, first.score)
    );
    let fallback = search(
        &Take(10),
        Limits {
            time: Some(Duration::ZERO),
            ..FULL
        },
    )
    .unwrap();
    assert_eq!((fallback.depth, fallback.score), (0, None));
    assert!(Take(10).moves().any(|t| t == fallback.best));
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Graph(u8);

// Every state collides deliberately. An index hit is never enough to reuse
// either the score or the move.
impl std::hash::Hash for Graph {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u8(0);
    }
}

impl Position for Graph {
    type Turn = u8;
    fn moves(&self) -> impl Iterator<Item = u8> + '_ {
        1..=self.0.min(3)
    }
    fn play_generated(&self, m: u8) -> Self {
        Self(self.0 - m)
    }
    fn static_score(&self) -> i32 {
        i32::from(self.0) * 19 % 17 - 8
    }
    fn priority(&self, t: u8) -> i32 {
        i32::from(t)
    }
}

fn oracle(board: Graph, depth: u8) -> i32 {
    if board.0 == 0 {
        return -WIN;
    }
    if depth == 0 {
        return board.static_score();
    }
    board
        .moves()
        .map(|m| -oracle(board.play_generated(m), depth - 1))
        .max()
        .unwrap()
}

#[test]
fn window_search_matches_exhaustive_values_even_with_collisions() {
    for n in 1..=13 {
        for depth in 1..=6 {
            let board = Graph(n);
            let result = search(&board, Limits { depth, ..FULL }).unwrap();
            let score = oracle(board, depth);
            assert_eq!(result.score, Some(score));
            assert_eq!(-oracle(board.play_generated(result.best), depth - 1), score);
        }
    }
}
