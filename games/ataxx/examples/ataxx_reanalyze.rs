//! Replay Ataxx from the initial board to retain pre-conversion history.
use crystaply_ataxx::{Action, Board, neural::Evaluator};

#[path = "../../../training/reanalysis.rs"]
mod reanalysis;

fn main() -> reanalysis::Result<()> {
    let path = std::env::args_os().nth(1).ok_or("expected a model path")?;
    let model = Evaluator::load(&std::fs::read(path)?)?;
    reanalysis::serve(
        |_| Ok((Board::default(), 0)),
        Action::policy_index,
        408,
        |board, actions| model.evaluate(board, actions),
    )
}
