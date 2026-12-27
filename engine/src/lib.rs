//! Shared interfaces for turn-based games with one or more actions per turn.
//!
//! - Implement [`Game`] for checked, individual actions. Control can stay
//!   with the same player after an action.
//! - Extend it with [`TreePosition`] for [`policy_search`]. The evaluator
//!   supplies priors and values. The game supplies exact outcomes and proofs.

mod game;
pub mod neural;
mod policy;
mod tree;
pub use self::policy::{
    Evaluation, PolicyResult, PolicySearch, PolicySession, Puct, Reuse, RootNoise, RootPolicy,
    SearchState, Simulations, TurnSearch, policy_search,
};
pub use self::tree::{Outcome, TreePosition, Visits};
pub use game::Game;
