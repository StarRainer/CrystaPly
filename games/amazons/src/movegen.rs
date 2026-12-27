use crate::Square;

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

pub(crate) fn squares(mut bits: u64) -> impl Iterator<Item = Square> {
    std::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let index = bits.trailing_zeros() as u8;
        bits &= bits - 1;
        Some(Square(index))
    })
}

/// Queens and arrows travel along the same eight rays.
pub(crate) fn targets(from: Square, occupied: u64) -> u64 {
    let mut result = 0;
    for (dx, dy) in [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ] {
        let (mut x, mut y) = from.xy();
        while let Some(to) = Square::new(x.wrapping_add_signed(dx), y.wrapping_add_signed(dy)) {
            if occupied & to.bit() != 0 {
                break;
            }
            result |= to.bit();
            (x, y) = to.xy();
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
