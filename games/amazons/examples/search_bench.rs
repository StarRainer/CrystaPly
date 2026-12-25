//! Fixed positions for comparing alpha-beta builds. Run in release mode.

use crystaply_amazons::Board;
use crystaply_engine::{Limits, search};
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut limits = Limits {
        depth: 56,
        nodes: None,
        time: None,
    };
    let mode = args.next().unwrap_or_else(|| "depth".into());
    let value = args.next().unwrap_or_else(|| "2".into());
    match mode.as_str() {
        "depth" => limits.depth = value.parse()?,
        "nodes" => limits.nodes = Some(value.parse()?),
        "ms" => limits.time = Some(Duration::from_millis(value.parse()?)),
        _ => return Err("expected depth, nodes or ms and a value".into()),
    }
    if args.next().is_some() {
        return Err("unexpected extra argument".into());
    }
    let mut board = Board::default();
    println!("ply,turns,depth,nodes,score,microseconds");
    for ply in 0..=30 {
        let turns: Vec<_> = board.turns().collect();
        if turns.is_empty() {
            return Err("benchmark reached an unexpected terminal state".into());
        }
        if ply % 10 == 0 {
            let start = Instant::now();
            let choice = search(&board, limits).ok_or("no move")?;
            let us = start.elapsed().as_micros();
            assert!(board.play(choice.best).is_some());
            let score = choice.score.map_or_else(String::new, |n| n.to_string());
            println!(
                "{ply},{},{},{},{score},{us}",
                turns.len(),
                choice.depth,
                choice.nodes
            );
        }
        board = board.play(turns[(ply * 799 + 259) % turns.len()]).unwrap();
    }
    Ok(())
}
