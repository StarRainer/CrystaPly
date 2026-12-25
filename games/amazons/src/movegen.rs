use crate::Square;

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
