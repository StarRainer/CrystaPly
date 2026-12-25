//! Emit deterministic positions and all legal logits for training.parity.
use crystaply_ataxx::{Board, Symmetry, neural::Evaluator};
use crystaply_engine::{Game, TreePosition};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected model path")?;
    let model = Evaluator::load(&std::fs::read(path)?)?;
    let mut board = Board::default();
    while board.outcome().is_none() {
        for symmetry in Symmetry::ALL {
            let position = board.transformed(symmetry);
            let (us, them, _) = position.planes();
            let mut actions: Vec<_> = position.legal_actions().map(|a| (a, 0.)).collect();
            let value = model.evaluate(&position, &mut actions);
            print!("{us} {them} {value}");
            for (action, score) in actions {
                print!(" {} {score}", action.policy_index());
            }
            println!();
        }
        // Clones increase occupancy, so the independent parity reader can
        // verify the entire legal mask without a separate history stream.
        let clones: Vec<_> = board
            .legal_actions()
            .filter(|a| a.jump_source().is_none())
            .collect();
        if clones.is_empty() {
            break;
        }
        board = board.advance(clones[(board.ply() as usize * 17 + 3) % clones.len()]);
    }
    Ok(())
}
