/// One clone plane and 16 jump planes, each indexed by destination.
pub const POLICY_SIZE: usize = 17 * 49;

// Source offsets from the destination, in row-major order on the outer ring.
const OFFSETS: [(i8, i8); 16] = [
    (-2, -2),
    (-1, -2),
    (0, -2),
    (1, -2),
    (2, -2),
    (-2, -1),
    (2, -1),
    (-2, 0),
    (2, 0),
    (-2, 1),
    (2, 1),
    (-2, 2),
    (-1, 2),
    (0, 2),
    (1, 2),
    (2, 2),
];

/// A validated square. Bit and tensor indices are both 7*y+x.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Square(pub(crate) u8);

impl Square {
    pub fn new(x: u8, y: u8) -> Option<Self> {
        (x < 7 && y < 7).then(|| Self(y * 7 + x))
    }

    pub fn xy(self) -> (u8, u8) {
        (self.0 % 7, self.0 / 7)
    }

    pub fn index(self) -> usize {
        self.0 as usize
    }

    pub(crate) fn bit(self) -> u64 {
        1 << self.0
    }
}

/// A complete, four-coordinate turn as received from a game record.
/// Unlike a search [Action], it retains the reported origin of a clone.
/// Use [super::Board::play] to check occupancy, geometry and repetition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Turn {
    pub from: Square,
    pub to: Square,
}

impl std::str::FromStr for Turn {
    type Err = &'static str;

    fn from_str(line: &str) -> Result<Self, Self::Err> {
        let mut fields = line.split_whitespace();
        let mut coord = || fields.next()?.parse::<u8>().ok();
        let mut square = || Square::new(coord()?, coord()?);
        let from = square().ok_or("invalid source")?;
        let to = square().ok_or("invalid destination")?;
        if fields.next().is_some() {
            return Err("expected four coordinates");
        }
        Ok(Self { from, to })
    }
}

impl std::fmt::Display for Turn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (x, y) = self.from.xy();
        let (u, v) = self.to.xy();
        write!(f, "{x} {y} {u} {v}")
    }
}

/// Equivalent clones have one representation regardless of their origin.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Action {
    pub(crate) source: Option<Square>,
    pub(crate) target: Square,
}

impl Action {
    /// Checks geometry only. Use the board to check occupancy and history.
    pub fn from_squares(from: Square, to: Square) -> Option<Self> {
        let (x, y) = from.xy();
        let (u, v) = to.xy();
        let source = match x.abs_diff(u).max(y.abs_diff(v)) {
            1 => None,
            2 => Some(from),
            _ => return None,
        };
        Some(Self { source, target: to })
    }

    pub fn destination(self) -> Square {
        self.target
    }

    pub fn jump_source(self) -> Option<Square> {
        self.source
    }

    pub fn policy_index(self) -> usize {
        let plane = self.source.map_or(0, |from| {
            let (x, y) = from.xy();
            let (u, v) = self.target.xy();
            let delta = (x as i8 - u as i8, y as i8 - v as i8);
            1 + OFFSETS.iter().position(|&d| d == delta).unwrap()
        });
        plane * 49 + self.target.index()
    }

    /// Off-board jumps are unused slots. A decoded action still needs the
    /// position's legality mask before it can be played.
    pub fn from_policy(index: usize) -> Option<Self> {
        let target = Square((index % 49) as u8);
        let plane = index / 49;
        let source = if plane == 0 {
            None
        } else {
            let (x, y) = target.xy();
            let &(dx, dy) = OFFSETS.get(plane - 1)?;
            Some(Square::new(
                x.checked_add_signed(dx)?,
                y.checked_add_signed(dy)?,
            )?)
        };
        Some(Self { source, target })
    }
}

/// A reflection in the vertical axis followed by zero to three quarter-turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Symmetry(u8);

impl Symmetry {
    pub const ALL: [Self; 8] = [
        Self(0),
        Self(1),
        Self(2),
        Self(3),
        Self(4),
        Self(5),
        Self(6),
        Self(7),
    ];

    pub fn square(self, square: Square) -> Square {
        let (mut x, mut y) = square.xy();
        if self.0 >= 4 {
            x = 6 - x;
        }
        for _ in 0..(self.0 % 4) {
            (x, y) = (6 - y, x);
        }
        Square(y * 7 + x)
    }

    pub fn action(self, action: Action) -> Action {
        Action {
            source: action.source.map(|s| self.square(s)),
            target: self.square(action.target),
        }
    }

    pub fn inverse(self) -> Self {
        if self.0 >= 4 {
            self
        } else {
            Self((4 - self.0) % 4)
        }
    }
}
