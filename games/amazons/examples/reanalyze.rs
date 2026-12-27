//! The first recorded decision is a queen move after the random opening.
use crystaply_amazons::{Board, neural::load_model};

#[path = "../../../training/reanalysis.rs"]
mod reanalysis;
use reanalysis::Layout;
#[path = "support/layout.rs"]
mod layout;

fn initial(fields: &mut std::str::SplitWhitespace<'_>) -> reanalysis::Result<(Board, u16)> {
    let us = fields.next().ok_or("missing queens")?.parse()?;
    let them = fields.next().ok_or("missing opposing queens")?.parse()?;
    let walls = fields.next().ok_or("missing arrows")?.parse()?;
    let board = Board::from_planes(us, them, walls, None).ok_or("invalid opening")?;
    Ok((board, 2 * walls.count_ones() as u16))
}

fn main() -> reanalysis::Result<()> {
    let path = std::env::args_os().nth(1).ok_or("expected a model path")?;
    let bytes = std::fs::read(path)?;
    let model = load_model(&bytes)?;
    reanalysis::serve(
        initial,
        layout::layout(&bytes),
        &bytes,
        |board, actions| model.evaluate(board, actions),
        |rows| model.evaluate_batch(rows),
    )
}
