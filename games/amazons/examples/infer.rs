//! Dump legal logits on deterministic playthroughs, then time batch-one inference.
use crystaply_amazons::{Board, Square, neural::load_model};
use crystaply_engine::{Game, TreePosition};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("infer MODEL")?;
    let model = load_model(&std::fs::read(path)?)?;
    let mut boards = Vec::new();
    let mut random = 1234_u64;
    for _ in 0..5 {
        let mut board = Board::default();
        loop {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            let Some(action) = board.sample(random) else {
                break;
            };
            let (a, b, c, s) = board.planes();
            let result = model.predict(&board);
            print!(
                "{a} {b} {c} {} {}",
                s.map(Square::index).unwrap_or(64),
                result.value
            );
            for step in board.legal_actions() {
                let (source, target) = step.policy_indices();
                let id = 64 * u16::from(source) + u16::from(target);
                print!(" {id} {}", result.logit(step));
            }
            println!();
            boards.push(board);
            board = board.advance(action);
        }
    }
    let start = Instant::now();
    for board in boards.iter().cycle().take(4096) {
        std::hint::black_box(model.predict(board));
    }
    eprintln!(
        "{:.2} us/position",
        start.elapsed().as_secs_f64() * 1e6 / 4096.0
    );
    Ok(())
}
