use super::Layout;
use crystaply_amazons::{Action, Board, neural::feature_planes};

pub fn layout(bytes: &[u8]) -> Layout<Board> {
    Layout {
        require_reference: true,
        side: 8,
        planes: if matches!(&bytes[..8], b"CPAZNET2" | b"CPAZNET4") {
            16
        } else {
            8
        },
        pad: 65 * 64,
        max_actions: 108,
        index: Action::policy_index,
        features: |board, planes| {
            if planes == 16 {
                feature_planes(board)
            } else {
                let mut result = [0; 16];
                result[..8].copy_from_slice(&feature_planes::<8>(board));
                result
            }
        },
    }
}
