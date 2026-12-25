//! A local smoke test for Amazons in Botzone's single-request Simple I/O mode.

use crystaply_amazons::{Action, Board, Square};
use crystaply_engine::Game;
use std::io;

fn position(input: &str) -> Result<Board, &'static str> {
    let mut lines = input.lines();
    let history_len = lines
        .next()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .and_then(|round| round.checked_mul(2))
        .and_then(|count| count.checked_sub(1))
        .ok_or("invalid round number")?;
    let mut board = Board::default();
    for index in 0..history_len {
        let mut fields = lines
            .next()
            .ok_or("incomplete move history")?
            .split_whitespace();
        let mut coords = [0_i16; 6];
        for coord in &mut coords {
            *coord = fields
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or("expected six coordinates")?;
        }
        if fields.next().is_some() {
            return Err("unexpected extra coordinate");
        }
        if index == 0 && coords == [-1; 6] {
            continue;
        }
        let square = |x, y| Square::new(u8::try_from(x).ok()?, u8::try_from(y).ok()?);
        let [x0, y0, x1, y1, x2, y2] = coords;
        let from = square(x0, y0).ok_or("invalid source")?;
        let to = square(x1, y1).ok_or("invalid destination")?;
        let arrow = square(x2, y2).ok_or("invalid arrow")?;
        board = board
            .after(Action::Move { from, to })
            .and_then(|moved| moved.after(Action::Shoot { to: arrow }))
            .ok_or("illegal turn in history")?;
    }
    Ok(board)
}

// Deterministic fixture for validating the adapter before introducing search.
fn first_turn(board: Board) -> Option<String> {
    let action = board.legal_actions().next()?;
    let Action::Move { from, to } = action else {
        return None;
    };
    let moved = board.after(action)?;
    let Action::Shoot { to: arrow } = moved.legal_actions().next()? else {
        return None;
    };
    let (x0, y0) = from.xy();
    let (x1, y1) = to.xy();
    let (x2, y2) = arrow.xy();
    Some(format!("{x0} {y0} {x1} {y1} {x2} {y2}"))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = io::read_to_string(io::stdin())?;
    let board = position(&input)?;
    let response = first_turn(board).ok_or("no legal turn")?;
    println!("{response}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crystaply_amazons::Player;

    #[test]
    fn replies_can_be_replayed_by_either_player() {
        let opening = "1\n-1 -1 -1 -1 -1 -1\n";
        let black = first_turn(position(opening).unwrap()).unwrap();
        let board = position(&format!("1\n{black}")).unwrap();
        assert_eq!(board.to_move(), Player::White);
        let white = first_turn(board).unwrap();
        let next = position(&format!("2\n-1 -1 -1 -1 -1 -1\n{black}\n{white}")).unwrap();
        assert_eq!(next.to_move(), Player::Black);
    }

    #[test]
    fn rejects_truncated_or_illegal_history() {
        for input in [
            "0",
            "1\n0 2 0",
            "2\n-1 -1 -1 -1 -1 -1",
            "1\n0 2 0 5 0 2",
            "1\n8 0 1 1 2 2",
        ] {
            assert!(position(input).is_err());
        }
    }
}
