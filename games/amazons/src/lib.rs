//! Botzone's 8×8 variant of the Game of the Amazons.
//!
//! A complete turn has two actions. Both belong to the same player.
//!
//! ```
//! use crystaply_amazons::{Action, Board, Player, Turn};
//! use crystaply_engine::Game;
//!
//! let board = Board::default();
//! let turn: Turn = "2 0 0 0 1 0".parse().unwrap();
//! let moved = board.after(Action::Move { from: turn.from, to: turn.to }).unwrap();
//! assert_eq!(moved.to_move(), Player::Black);
//! let next = moved.after(Action::Shoot { to: turn.arrow }).unwrap();
//! assert_eq!(next.to_move(), Player::White);
//! assert_eq!(board.play(turn), Some(next));
//! ```

mod board;
mod evaluation;
mod movegen;
pub mod neural;
mod turn;

pub use self::turn::Turn;
pub use board::{Action, Board, Player, Square};
