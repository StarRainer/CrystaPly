use super::Layout;
use crystaply_ataxx::{Action, Board};

pub fn layout(_bytes: &[u8]) -> Layout<Board> {
    Layout {
        require_reference: false,
        side: 7,
        planes: 8,
        pad: 17 * 49,
        max_actions: 24 * 17,
        index: Action::policy_index,
        features: |board, _| {
            let mut result = [0; 16];
            result[..8].copy_from_slice(&board.features());
            result
        },
    }
}
