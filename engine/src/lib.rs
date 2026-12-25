//! Shared interfaces for turn-based games with one or more actions per turn.

mod game;
mod policy;
mod search;
mod tree;
pub use self::policy::{PolicyResult, Puct, policy_search};
pub use self::tree::{TreePosition, Uct, Visits, tree_policy, tree_search};

pub use self::search::{Choice, Limits, Position, WIN, search};
pub use game::Game;
