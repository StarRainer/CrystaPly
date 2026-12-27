//! Encode a searched Ataxx turn in the same order for self-play and matches.
use crystaply_ataxx::{Action, MAX_PLIES};

/// Bound the move records only. The self-play game header is separate.
pub(super) fn max_moves_bytes(max_actions: usize, bytes_per_action: usize) -> usize {
    usize::from(MAX_PLIES) * (15 + bytes_per_action * max_actions)
}

pub fn searched(data: &mut Vec<u8>, played: Action, target: &super::SearchTarget<Action>) {
    data.extend_from_slice(&(played.policy_index() as u16).to_le_bytes());
    target.write_header(data, |a| a.policy_index() as u16);
    for (act, count) in &target.root.actions {
        data.extend_from_slice(&(act.policy_index() as u16).to_le_bytes());
        data.extend_from_slice(&count.to_le_bytes());
    }
}
