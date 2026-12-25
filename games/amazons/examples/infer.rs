//! Dump legal logits on deterministic playthroughs, then time batch-one inference.
use crystaply_amazons::{Action, Board, Square, neural::Network};
use crystaply_engine::{Game, TreePosition};
use std::time::Instant;

fn index(s: Square) -> u8 {
    let (x, y) = s.xy();
    y * 8 + x
}

fn run<const C: usize>(bytes: &[u8]) -> Result<(), &'static str> {
    let model = Network::<C>::load(bytes)?;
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
                s.map(index).unwrap_or(64),
                result.value
            );
            for step in board.legal_actions() {
                let id = match step {
                    Action::Shoot { to } => 4096 + u16::from(index(to)),
                    Action::Move { from, to } => 64 * u16::from(index(from)) + u16::from(index(to)),
                };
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read(std::env::args().nth(1).ok_or("infer MODEL")?)?;
    match bytes.get(8..12) {
        Some([24, 0, 0, 0]) => run::<24>(&bytes)?,
        Some([32, 0, 0, 0]) => run::<32>(&bytes)?,
        Some([48, 0, 0, 0]) => run::<48>(&bytes)?,
        Some([16, 0, 0, 0]) => run::<16>(&bytes)?,
        _ => return Err("unsupported width".into()),
    }
    Ok(())
}
