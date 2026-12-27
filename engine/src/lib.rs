//! Shared interfaces for turn-based games with one or more actions per turn.
//!
//! - Implement [`Game`] for checked, individual actions. Control can stay
//!   with the same player after an action.
//! - Extend it with [`TreePosition`] for [`tree_search`] and [`policy_search`].
//!   Both follow actions until the player changes.
//! - Implement [`Position`] independently for [`search`]. Each edge is a
//!   complete turn and must pass control to the opponent.

mod game;
pub mod neural;
mod policy;
mod search;
mod tree;
pub use self::policy::{
    Evaluation, PolicyResult, PolicySearch, PolicySession, Puct, Reuse, RootNoise, RootPolicy,
    SearchState, Simulations, TurnSearch, policy_search,
};
pub use self::tree::{Outcome, TreePosition, Uct, Visits, tree_policy, tree_search};

pub use self::search::{Choice, Limits, Position, WIN, search};
pub use game::Game;
