use crystaply_engine::{Limits, Position, WIN, search};
use std::time::Duration;

// Remove one or two stones. No legal move loses.
#[derive(Clone, Copy)]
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
