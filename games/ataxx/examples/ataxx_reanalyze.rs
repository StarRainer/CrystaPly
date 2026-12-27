//! Replay Ataxx from the initial board to retain pre-conversion history.
use crystaply_ataxx::{Board, neural::Evaluator};

#[path = "../../../training/reanalysis.rs"]
mod reanalysis;
use reanalysis::Layout;
#[path = "support/layout.rs"]
mod layout;

fn main() -> reanalysis::Result<()> {
    let path = std::env::args_os().nth(1).ok_or("expected a model path")?;
    let bytes = std::fs::read(path)?;
    let model = Evaluator::load(&bytes)?;
    reanalysis::serve(
        |_| Ok((Board::default(), 0)),
        layout::layout(&bytes),
        &bytes,
        |board, actions| model.evaluate(board, actions),
        |rows| model.evaluate_batch(rows),
    )
}
