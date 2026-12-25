//! Botzone's 8×8 variant of the Game of the Amazons.

mod board;
mod evaluation;
mod movegen;
pub mod neural;
mod turn;

pub use self::turn::Turn;
pub use board::{Action, Board, Player, Square};
