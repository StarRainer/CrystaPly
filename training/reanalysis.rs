//! One persistent worker per model. Each line contains one complete game.
//! A zero budget replays the historical action without searching that position.
#[path = "targets.rs"]
mod targets;

use crystaply_engine::TreePosition;
use std::io::{self, BufRead, Write};
use std::time::Instant;
use targets::SearchTarget;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn serve<P: TreePosition>(
    initial: impl Fn(&mut std::str::SplitWhitespace<'_>) -> Result<(P, u16)>,
    index: fn(P::Action) -> usize,
    evaluate: impl Fn(&P, &mut [(P::Action, f32)]) -> f32,
) -> Result<()> {
    let mut stdout = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let id: u64 = fields.next().ok_or("missing game ID")?.parse()?;
        let (mut board, mut decision) = initial(&mut fields)?;
        let mut phase = 0u8;
        let mut data = id.to_le_bytes().to_vec();
        while let Some(played) = fields.next() {
            let played: u16 = played.parse()?;
            let visits: u32 = fields.next().ok_or("missing decision budget")?.parse()?;
            let action = board
                .legal_actions()
                .find(|&a| index(a) == usize::from(played))
                .ok_or("illegal replay action")?;
            if visits > 0 {
                let start = Instant::now();
                let search = SearchTarget::search(board.clone(), visits, &evaluate);
                let elapsed = u64::try_from(start.elapsed().as_nanos())?;
                data.extend_from_slice(&decision.to_le_bytes());
                data.push(phase);
                data.extend_from_slice(&elapsed.to_le_bytes());
                search.write_header(&mut data, |a| index(a) as u16);
                for (a, n) in search.root.actions {
                    data.extend_from_slice(&u16::try_from(index(a))?.to_le_bytes());
                    data.extend_from_slice(&n.to_le_bytes());
                }
            }
            // A new search may prefer another move. Always replay the original one.
            let next = board.advance(action);
            phase = if next.to_move() == board.to_move() {
                phase + 1
            } else {
                0
            };
            board = next;
            decision += 1;
        }
        if board.legal_actions().next().is_some() {
            return Err("incomplete game".into());
        }
        // Publish only complete frames. The caller verifies every returned key.
        stdout.write_all(&u32::try_from(data.len())?.to_le_bytes())?;
        stdout.write_all(&data)?;
        stdout.flush()?;
    }
    Ok(())
}
