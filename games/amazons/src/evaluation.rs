//! Static evaluation at complete turn boundaries. All values are relative to
//! the player about to move. No platform data or external model is needed.

use crate::movegen::squares;
use crate::{Board, Player};
use crystaply_engine::Game;

const RIGHT: u64 = 0xfefe_fefe_fefe_fefe;
const LEFT: u64 = 0x7f7f_7f7f_7f7f_7f7f;

#[inline]
pub(crate) fn neighbors(bits: u64) -> u64 {
    let sides = ((bits << 1) & RIGHT) | ((bits >> 1) & LEFT);
    let rows = sides | bits;
    sides | (rows << 8) | (rows >> 8)
}

/// Parallel prefix fill. Each step doubles the length of the open ray.
#[inline]
pub(crate) fn reach(bits: u64, empty: u64) -> u64 {
    macro_rules! ray {
        ($shift:tt, $n:literal, $edge:expr) => {{
            let mut paths = empty & $edge;
            let mut filled = bits | (paths & (bits $shift $n));
            paths &= paths $shift $n;
            filled |= paths & (filled $shift (2 * $n));
            paths &= paths $shift (2 * $n);
            filled | (paths & (filled $shift (4 * $n)))
        }}
    }
    (ray!(<<, 1, RIGHT)
        | ray!(>>, 1, LEFT)
        | ray!(<<, 8, !0)
        | ray!(>>, 8, !0)
        | ray!(<<, 9, RIGHT)
        | ray!(>>, 7, RIGHT)
        | ray!(<<, 7, LEFT)
        | ray!(>>, 9, LEFT))
        & !bits
}

#[inline]
fn balance(a: u64, b: u64) -> i32 {
    a.count_ones() as i32 - b.count_ones() as i32
}

#[derive(Default)]
struct Control {
    first: i32,
    immediate: i32,
    exclusive: i32,
    shared: u64,
}

#[derive(Default)]
pub(crate) struct Map {
    pub(crate) first: [u64; 2],
    pub(crate) immediate: [u64; 2],
    pub(crate) seen: [u64; 2],
}

/// Flood both distance maps in lockstep. A tie contributes to neither side.
/// Previously visited empty squares still transmit a queen ray.
pub(crate) fn distance_map(mut a: u64, mut b: u64, empty: u64, queen: bool) -> Map {
    let mut seen_a = 0;
    let mut seen_b = 0;
    let mut result = Map::default();
    let step = |bits| {
        if queen {
            reach(bits, empty)
        } else {
            neighbors(bits) & empty
        }
    };
    let mut unclaimed = empty;
    loop {
        a = step(a) & !seen_a;
        b = step(b) & !seen_b;
        if a | b == 0 {
            break;
        }
        if unclaimed == empty {
            result.immediate = [a, b];
        }
        result.first[0] |= a & !b & unclaimed;
        result.first[1] |= b & !a & unclaimed;
        unclaimed &= !(a | b);
        seen_a |= a;
        seen_b |= b;
        if seen_a & seen_b == empty {
            break;
        }
    }
    result.seen = [seen_a, seen_b];
    result
}

fn control(a: u64, b: u64, empty: u64, queen: bool) -> Control {
    let map = distance_map(a, b, empty, queen);
    Control {
        first: balance(map.first[0], map.first[1]),
        immediate: balance(map.immediate[0], map.immediate[1]),
        exclusive: balance(map.seen[0], map.seen[1]),
        shared: map.seen[0] & map.seen[1],
    }
}

// Diminishing returns for extra exits on a queen that is already free.
// The per-piece sum distinguishes a trapped queen from overlapping coverage.
fn freedom(pieces: u64, empty: u64, shared: u64) -> i32 {
    squares(pieces)
        .map(|sq| {
            let landings = reach(sq.bit(), empty);
            let access = (landings & shared).count_ones();
            let adjacent = (neighbors(sq.bit()) & empty).count_ones();
            ((1 + access) * (1 + adjacent)).ilog2() as i32
        })
        .sum()
}

impl Board {
    /// Estimate a position from the current player's perspective. The public
    /// baseline uses the board area as its score unit. Terminal wins and losses
    /// belong to the search. A pending arrow has no static score.
    pub fn evaluate(&self) -> Option<i32> {
        if !self.at_turn_start() {
            return None;
        }
        Some(self.estimate())
    }

    pub(crate) fn estimate(&self) -> i32 {
        let a = self.pieces(self.to_move());
        let b = self.pieces(Player::Black) ^ self.pieces(Player::White) ^ a;
        let empty = !self.occupied();
        let q = control(a, b, empty, true);
        let area = u64::BITS as i32;
        if q.shared == 0 {
            return q.exclusive * area;
        }
        let k = control(a, b, empty, false);
        let freedom_delta = freedom(a, empty, q.shared) - freedom(b, empty, q.shared);
        // Average two first-arrival estimates. As contact shrinks, replace
        // short-range pressure by the size of uncontested regions.
        let contact = q.shared.count_ones() as i32;
        let ownership = (q.first + k.first) * area / 2;
        let pressure = (q.immediate + k.immediate) / 2 + freedom_delta;
        (ownership + pressure * contact + q.exclusive * (area - contact)) / 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::targets;

    #[test]
    fn parallel_rays_match_square_walks() {
        let mut sample = 13u64;
        for _ in 0..2000 {
            sample = sample.wrapping_mul(6364136223846793005).wrapping_add(1);
            let start = sample & sample.rotate_left(1);
            let empty = !sample;
            let expected = squares(start).fold(0, |mask, s| mask | targets(s, !empty));
            assert_eq!(reach(start, empty), expected);
        }
    }

    #[test]
    fn independent_rooms_and_ties() {
        let a = 1;
        let b = 1 << 7;
        for queen in [true, false] {
            let r = control(a, b, 0b0110_1110, queen);
            assert_eq!((r.first, r.exclusive, r.shared), (1, 1, 0));
            let r = control(a, 1 << 6, 0b0011_1110, queen);
            assert_eq!((r.first, r.exclusive, r.shared), (0, 0, 0b0011_1110));
        }
    }

    #[test]
    fn opening_and_partial_turn() {
        let board = Board::default();
        assert_eq!(board.evaluate(), Some(0));
        let partial = board.after(board.legal_actions().next().unwrap()).unwrap();
        assert_eq!(partial.evaluate(), None);
    }
}
