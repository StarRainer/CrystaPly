//! Botzone Simple I/O shared by single-request and persistent players.

use std::io::{BufRead, Write};
use std::time::Instant;

type Apply<B> = fn(B, &str, bool) -> Result<B, &'static str>;

pub const MARKER: &str = ">>>BOTZONE_REQUEST_KEEP_RUNNING<<<";

pub fn read_position<B: Default>(
    input: &mut impl BufRead,
    apply_line: Apply<B>,
) -> Result<B, Box<dyn std::error::Error>> {
    let mut line = String::new();
    input.read_line(&mut line)?;
    let history_len = line
        .trim()
        .parse::<usize>()
        .ok()
        .and_then(|round| round.checked_mul(2))
        .and_then(|count| count.checked_sub(1))
        .ok_or("invalid round number")?;
    let mut board = B::default();
    for index in 0..history_len {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Err("incomplete move history".into());
        }
        board = apply_line(board, &line, index == 0)?;
    }
    Ok(board)
}

pub fn play<
    B: Default + Clone,
    T: std::fmt::Display + std::str::FromStr<Err = &'static str> + Copy,
>(
    mut input: impl BufRead,
    mut output: impl Write,
    mut started: Instant,
    keep_running: bool,
    apply_line: Apply<B>,
    mut choose: impl FnMut(B, Instant, Option<[T; 2]>) -> Result<T, &'static str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut board = read_position(&mut input, apply_line)?;
    let mut line = String::new();
    let mut history = None;
    loop {
        let own = choose(board.clone(), started, history)?;
        let turn = own.to_string();
        // Check exactly the line the platform will receive.
        board = apply_line(board, &turn, false)?;
        writeln!(output, "{turn}")?;
        if !keep_running {
            return Ok(output.flush()?);
        }
        writeln!(output, "{MARKER}")?;
        output.flush()?;

        // The first request can end in empty data and globaldata lines.
        loop {
            line.clear();
            if input.read_line(&mut line)? == 0 {
                return Ok(());
            }
            if !line.trim().is_empty() {
                break;
            }
        }
        // Botzone may suspend the process while it waits for the opponent.
        started = Instant::now();
        board = apply_line(board, &line, false)?;
        // Both turns were accepted on their actual boards. A restart never
        // supplies a partial path from an earlier process.
        history = Some([own, line.trim().parse()?]);
    }
}
