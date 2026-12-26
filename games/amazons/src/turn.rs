use crate::movegen::{squares, targets};
use crate::{Action, Board, Square};
use crystaply_engine::Game;
use std::{convert::TryFrom, fmt, str::FromStr};

/// A queen move and a shot, in that order.
///
/// Text notation is `from_x from_y to_x to_y arrow_x arrow_y`. Parsing checks
/// the six coordinates. Use [`Board::play`] to check legality on a board.
///
/// ```
/// use crystaply_amazons::{Board, Turn};
/// let turn: Turn = "2 0 0 0 2 0".parse().unwrap();
/// assert_eq!(turn.from, turn.arrow); // The vacated square is a legal target.
/// assert!(Board::default().play(turn).is_some());
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Turn {
    pub from: Square,
    pub to: Square,
    pub arrow: Square,
}

impl Turn {
    /// The two search edges of a complete turn, including a shot back to the origin.
    pub fn actions(self) -> [Action; 2] {
        [
            Action::Move {
                from: self.from,
                to: self.to,
            },
            Action::Shoot { to: self.arrow },
        ]
    }
}

impl TryFrom<&[Action]> for Turn {
    type Error = &'static str;

    /// Convert one complete action-search path into a turn.
    fn try_from(path: &[Action]) -> Result<Self, Self::Error> {
        match *path {
            [Action::Move { from, to }, Action::Shoot { to: arrow }] => {
                Ok(Self { from, to, arrow })
            }
            _ => Err("expected a queen move followed by a shot"),
        }
    }
}

impl FromStr for Turn {
    type Err = &'static str;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let mut fields = text.split_whitespace();
        let mut square = || {
            let x = fields.next()?.parse().ok()?;
            let y = fields.next()?.parse().ok()?;
            Square::new(x, y)
        };
        let turn = Self {
            from: square().ok_or("invalid source")?,
            to: square().ok_or("invalid destination")?,
            arrow: square().ok_or("invalid arrow")?,
        };
        if fields.next().is_some() {
            return Err("unexpected extra coordinate");
        }
        Ok(turn)
    }
}

impl fmt::Display for Turn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (x0, y0) = self.from.xy();
        let (x1, y1) = self.to.xy();
        let (x2, y2) = self.arrow.xy();
        write!(f, "{x0} {y0} {x1} {y1} {x2} {y2}")
    }
}

impl Board {
    /// Validate both actions and return the next player's position.
    pub fn play(&self, turn: Turn) -> Option<Self> {
        let [movement, shot] = turn.actions();
        self.after(movement)?.after(shot)
    }

    /// Enumerate complete legal turns. Empty during the shooting phase.
    pub fn turns(&self) -> impl Iterator<Item = Turn> + '_ {
        let occupied = self.occupied();
        self.legal_actions()
            .filter_map(|action| match action {
                Action::Move { from, to } => Some((from, to)),
                Action::Shoot { .. } => None,
            })
            .flat_map(move |(from, to)| {
                let rays = targets(to, occupied ^ from.bit() ^ to.bit());
                squares(rays).map(move |arrow| Turn { from, to, arrow })
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_turns_round_trip_in_both_representations() {
        for turn in Board::default().turns() {
            assert_eq!(turn.to_string().parse(), Ok(turn));
            let Turn { from, to, arrow } = turn;
            let path = [Action::Move { from, to }, Action::Shoot { to: arrow }];
            assert_eq!(Turn::try_from(path.as_slice()), Ok(turn));
            assert!(Turn::try_from(&path[..1]).is_err());
            assert!(Turn::try_from([path[1], path[0]].as_slice()).is_err());
        }
    }

    #[test]
    fn parsing_checks_coordinates_and_play_checks_legality() {
        for text in ["1 2", "1 2 3 4 5 8", "1 2 3 4 5 6 7", "-1 -1 -1 -1 -1 -1"] {
            assert!(text.parse::<Turn>().is_err());
        }
        let blocked = "2 0\t5 0 2 0\r\n".parse().unwrap();
        assert!(Board::default().play(blocked).is_none());
    }
}
