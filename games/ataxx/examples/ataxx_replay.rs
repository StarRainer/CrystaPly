//! Verify completed games from a stream of four-coordinate moves.
//! Separate games with a blank line. Results use Black's perspective.
use crystaply_ataxx::{Board, Player, Square};
use crystaply_engine::Game;
use std::io::{self, BufRead, Write};

fn finish(board: &Board, output: &mut impl Write) -> Result<(), Box<dyn std::error::Error>> {
    if board.ply() == 0 {
        return Ok(());
    }
    let score = board.outcome().ok_or("incomplete Ataxx game")? as i8;
    let black = if board.to_move() == Player::Black {
        score
    } else {
        -score
    };
    writeln!(output, "{} {black}", board.ply())?;
    Ok(())
}

fn replay(input: impl BufRead, mut output: impl Write) -> Result<(), Box<dyn std::error::Error>> {
    let mut board = Board::default();
    for (index, line) in input.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            finish(&board, &mut output)?;
            board = Board::default();
            continue;
        }
        let mut fields = line.split_whitespace();
        let mut coord = || fields.next()?.parse::<u8>().ok();
        let mut square = || Square::new(coord()?, coord()?);
        board = square()
            .zip(square())
            .filter(|_| fields.next().is_none())
            .and_then(|(from, to)| board.play(from, to))
            .ok_or_else(|| format!("invalid Ataxx move on line {}", index + 1))?;
    }
    finish(&board, &mut output)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    replay(io::stdin().lock(), io::stdout().lock())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLACK: &str = "0 0 2 0\n0 6 2 4\n2 0 4 0\n2 4 4 2\n4 0 5 1\n";
    const WHITE: &str = "0 0 2 2\n6 0 6 2\n2 2 4 4\n6 2 6 4\n4 4 4 5\n6 4 5 5";

    #[test]
    fn scores_both_colors_and_flushes_the_last_game_at_eof() {
        let games = format!("{BLACK}\n{WHITE}");
        let mut result = Vec::new();
        replay(games.as_bytes(), &mut result).unwrap();
        assert_eq!(result, b"5 1\n6 -1\n");
    }

    #[test]
    fn incomplete_circular_and_extra_moves_fail() {
        for bad in [
            "0 0 1 1\n",
            "0 0 2 0\n6 0 4 0\n2 0 0 0\n4 0 6 0\n0 0 2 0\n",
            &format!("{BLACK}6 0 5 0\n"),
            "0 0 2 0 0\n",
        ] {
            assert!(replay(bad.as_bytes(), io::sink()).is_err());
        }
    }
}
