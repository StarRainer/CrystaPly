//! Shared interfaces for turn-based games with one or more actions per turn.

mod game;
mod search;

pub use self::search::{Choice, Limits, Position, WIN, search};
pub use game::Game;
