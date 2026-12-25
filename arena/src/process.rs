use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

const MARKER: &str = ">>>BOTZONE_REQUEST_KEEP_RUNNING<<<";
const LIMIT: usize = 8192;

struct Worker {
    child: Child,
    replies: Receiver<io::Result<String>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn response(reader: &mut impl BufRead, keep: bool) -> io::Result<String> {
    let mut first = String::new();
    let mut left = LIMIT;
    loop {
        let mut line = String::new();
        let n = reader.by_ref().take(left as u64).read_line(&mut line)?;
        if n == 0 || n == left {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing or oversized reply",
            ));
        }
        left -= n;
        if first.is_empty() {
            first = line;
            if !keep {
                return Ok(first);
            }
        } else if line.trim() == MARKER {
            return Ok(first);
        }
    }
}

pub struct Bot {
    pub executable: PathBuf,
    pub keep: bool,
}

impl Bot {
    fn spawn(&self) -> io::Result<Worker> {
        let mut child = Command::new(&self.executable)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut output = BufReader::new(child.stdout.take().unwrap());
        let (tx, replies) = mpsc::sync_channel(1);
        let keep = self.keep;
        thread::spawn(move || {
            loop {
                let message = response(&mut output, keep);
                let done = message.is_err() || !keep;
                if tx.send(message).is_err() || done {
                    break;
                }
            }
        });
        Ok(Worker { child, replies })
    }

    pub fn start(&self) -> io::Result<Session> {
        Ok(Session {
            active: if self.keep { Some(self.spawn()?) } else { None },
        })
    }
}

#[derive(Debug, PartialEq)]
pub enum Fault {
    Timeout,
    Protocol,
    Illegal,
}

pub struct Session {
    active: Option<Worker>,
}

impl Session {
    pub fn ask(
        &mut self,
        bot: &Bot,
        request: &str,
        limit: Duration,
    ) -> io::Result<Result<(String, Duration), Fault>> {
        let mut single;
        let worker = match &mut self.active {
            Some(running) => running,
            None => {
                single = bot.spawn()?;
                &mut single
            }
        };
        // Both processes start outside the per-move clock.
        let started = Instant::now();
        let input = worker.child.stdin.as_mut().unwrap();
        if input.write_all(request.as_bytes()).is_err() {
            return Ok(Err(Fault::Protocol));
        }
        if !bot.keep {
            drop(worker.child.stdin.take());
        }
        let result = worker
            .replies
            .recv_timeout(limit.saturating_sub(started.elapsed()));
        let elapsed = started.elapsed();
        Ok(match result {
            Err(RecvTimeoutError::Timeout) => Err(Fault::Timeout),
            Ok(Ok(_)) if elapsed > limit => Err(Fault::Timeout),
            Ok(Ok(line)) => Ok((line, elapsed)),
            _ => Err(Fault::Protocol),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistent_messages_are_framed_and_bounded() {
        let data = format!("first\ndebug\n{MARKER}\nsecond\n{MARKER}\n");
        let mut bytes = data.as_bytes();
        assert_eq!(response(&mut bytes, true).unwrap().trim(), "first");
        assert_eq!(response(&mut bytes, true).unwrap().trim(), "second");
        assert!(response(&mut &b"missing marker\n"[..], true).is_err());
        assert!(response(&mut &[b'a'; LIMIT][..], false).is_err());
    }
}
