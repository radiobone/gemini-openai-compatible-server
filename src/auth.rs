use std::fmt;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::config::{
    resolve_cookie_input, resolve_env_file_path, save_cookie_to_env_file, ParsedCookieInput,
};

const MAX_STDIN_COOKIE_BYTES: usize = 1_048_576; // 1 MiB

#[derive(Clone, PartialEq, Eq)]
pub struct AuthApplyResult {
    pub cookie_header: String,
    pub env_path: PathBuf,
    pub cookie_count: usize,
    pub has_secure_1psid: bool,
    pub wrapped_bare_value: bool,
}

impl fmt::Debug for AuthApplyResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthApplyResult")
            .field("cookie_header", &"<REDACTED>")
            .field("env_path", &self.env_path)
            .field("cookie_count", &self.cookie_count)
            .field("has_secure_1psid", &self.has_secure_1psid)
            .field("wrapped_bare_value", &self.wrapped_bare_value)
            .finish()
    }
}

impl AuthApplyResult {
    pub fn format_summary_lines(&self, cwd: &Path) -> Vec<String> {
        let display_path = self
            .env_path
            .strip_prefix(cwd)
            .unwrap_or(&self.env_path)
            .display();
        let noun = if self.cookie_count == 1 {
            "cookie"
        } else {
            "cookies"
        };
        let mut lines = vec![format!(
            "Saved Gemini cookie to {display_path} ({} {noun})",
            self.cookie_count
        )];
        if self.wrapped_bare_value {
            lines.push(
                "  Note: Wrapped bare value as __Secure-1PSID=...; if Gemini rejects the session, re-run with --auth and paste the full Cookie header (including __Secure-1PSIDTS)."
                    .to_string(),
            );
        } else if !self.has_secure_1psid {
            lines.push(
                "  Warning: Cookie does not contain \"__Secure-1PSID\"; live gemini.google.com requests typically require __Secure-1PSID (and __Secure-1PSIDTS)."
                    .to_string(),
            );
        }
        lines
    }
}

/// Returns `true` when an interactively pasted buffer clearly needs more lines
/// (e.g., multi-line `Copy as cURL` with `\` continuations, pretty-printed JSON,
/// or leading `#` Netscape comments). Pressing Enter on an empty line (`\n\n`)
/// always terminates input so the user is never trapped.
pub fn needs_more_interactive_lines(buf: &str) -> bool {
    if buf.ends_with("\n\n") || buf.ends_with("\r\n\r\n") {
        return false;
    }

    let trimmed = buf.trim();
    if trimmed.is_empty() {
        return false;
    }

    if trimmed.starts_with('[') || trimmed.starts_with('{') {
        return serde_json::from_str::<Value>(trimmed).is_err();
    }

    let non_empty_lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .collect();

    if non_empty_lines.is_empty() {
        return false;
    }

    if non_empty_lines.iter().all(|l| l.trim_start().starts_with('#')) {
        return true;
    }

    let last = non_empty_lines[non_empty_lines.len() - 1];
    last.ends_with('\\') || last.ends_with('^')
}

pub fn read_interactive_from_buf_read<R: BufRead>(reader: &mut R) -> Result<String, String> {
    let mut buf = String::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("Failed reading cookie from stdin: {e}"))?;
        if n == 0 {
            break;
        }
        if buf.len().saturating_add(line.len()) > MAX_STDIN_COOKIE_BYTES {
            return Err("Cookie input exceeds 1 MiB size limit.".to_string());
        }
        buf.push_str(&line);
        if buf.trim().is_empty() || !needs_more_interactive_lines(&buf) {
            break;
        }
    }
    Ok(buf)
}

#[cfg(unix)]
struct TermiosGuard {
    fd: libc::c_int,
    orig: libc::termios,
}

#[cfg(unix)]
impl Drop for TermiosGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = libc::tcsetattr(self.fd, libc::TCSANOW, &self.orig);
        }
    }
}

#[cfg(unix)]
fn pop_last_utf8_char(bytes: &mut Vec<u8>) {
    if matches!(bytes.last(), None | Some(b'\n')) {
        return;
    }
    while let Some(&last) = bytes.last() {
        bytes.pop();
        // UTF-8 continuation bytes have the high two bits equal to 10xxxxxx.
        if (last & 0b1100_0000) != 0b1000_0000 {
            break;
        }
    }
}

#[cfg(unix)]
fn read_interactive_tty_unix() -> Result<String, String> {
    use std::mem::MaybeUninit;
    use std::os::fd::AsRawFd;

    let stdin = io::stdin();
    let fd = stdin.as_raw_fd();

    let mut orig = MaybeUninit::<libc::termios>::uninit();
    let got_attrs = unsafe { libc::tcgetattr(fd, orig.as_mut_ptr()) } == 0;
    if !got_attrs {
        let mut stderr = io::stderr();
        let _ = write!(
            stderr,
            "Paste your Gemini cookie (Cookie header, cURL, JSON, or __Secure-1PSID) and press Enter: "
        );
        let _ = stderr.flush();
        let mut locked = stdin.lock();
        return read_interactive_from_buf_read(&mut locked);
    }

    let orig = unsafe { orig.assume_init() };
    let mut raw = orig;
    // Disable ICANON (avoids macOS 1024-byte MAX_CANON paste truncation!),
    // ECHO (keeps secrets out of terminal scrollback), and ISIG (so Ctrl+C
    // restores terminal state cleanly through TermiosGuard).
    raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG);
    raw.c_cc[libc::VMIN] = 1;
    raw.c_cc[libc::VTIME] = 0;

    let set_ok = unsafe { libc::tcsetattr(fd, libc::TCSANOW, &raw) } == 0;
    let _guard = if set_ok {
        Some(TermiosGuard { fd, orig })
    } else {
        None
    };

    {
        let mut stderr = io::stderr();
        let hint = if set_ok {
            "Paste your Gemini cookie (hidden; accepts Cookie header, cURL, JSON, or __Secure-1PSID) and press Enter: "
        } else {
            "Paste your Gemini cookie (Cookie header, cURL, JSON, or __Secure-1PSID) and press Enter: "
        };
        let _ = write!(stderr, "{hint}");
        let _ = stderr.flush();
    }

    if !set_ok {
        let mut locked = stdin.lock();
        return read_interactive_from_buf_read(&mut locked);
    }

    let mut bytes: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut prev_was_cr = false;

    loop {
        let n = unsafe { libc::read(fd, chunk.as_mut_ptr().cast(), chunk.len()) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            drop(_guard);
            eprintln!();
            return Err(format!("Failed reading cookie from terminal: {err}"));
        }
        if n == 0 {
            break;
        }

        let mut saw_eof = false;
        for &b in &chunk[..n as usize] {
            match b {
                0x03 => {
                    // Ctrl+C
                    drop(_guard);
                    eprintln!();
                    return Err("Authentication cancelled.".to_string());
                }
                0x04 => {
                    // Ctrl+D
                    saw_eof = true;
                    break;
                }
                0x7f | 0x08 => {
                    // Backspace / DEL
                    prev_was_cr = false;
                    pop_last_utf8_char(&mut bytes);
                }
                b'\r' => {
                    prev_was_cr = true;
                    bytes.push(b'\n');
                }
                b'\n' => {
                    if prev_was_cr {
                        prev_was_cr = false;
                    } else {
                        bytes.push(b'\n');
                    }
                }
                other => {
                    prev_was_cr = false;
                    bytes.push(other);
                }
            }
            if bytes.len() > MAX_STDIN_COOKIE_BYTES {
                drop(_guard);
                eprintln!();
                return Err("Cookie input exceeds 1 MiB size limit.".to_string());
            }
        }

        if saw_eof {
            break;
        }

        if bytes.ends_with(b"\n") {
            let text = String::from_utf8_lossy(&bytes);
            if text.trim().is_empty() || !needs_more_interactive_lines(&text) {
                break;
            }
        }
    }

    drop(_guard);
    eprintln!();

    String::from_utf8(bytes)
        .map_err(|_| "Cookie input contained invalid UTF-8 bytes.".to_string())
}

#[cfg(not(unix))]
fn read_interactive_tty_fallback() -> Result<String, String> {
    let mut stderr = io::stderr();
    let _ = write!(
        stderr,
        "Paste your Gemini cookie (Cookie header, cURL, JSON, or __Secure-1PSID) and press Enter: "
    );
    let _ = stderr.flush();
    let stdin = io::stdin();
    let mut locked = stdin.lock();
    read_interactive_from_buf_read(&mut locked)
}

fn read_cookie_from_stdin() -> Result<String, String> {
    let stdin = io::stdin();
    if stdin.is_terminal() {
        #[cfg(unix)]
        {
            read_interactive_tty_unix()
        }
        #[cfg(not(unix))]
        {
            read_interactive_tty_fallback()
        }
    } else {
        let mut raw = String::new();
        stdin
            .take((MAX_STDIN_COOKIE_BYTES + 1) as u64)
            .read_to_string(&mut raw)
            .map_err(|e| format!("Failed reading cookie from stdin: {e}"))?;
        if raw.len() > MAX_STDIN_COOKIE_BYTES {
            return Err("Cookie input exceeds 1 MiB size limit.".to_string());
        }
        Ok(raw)
    }
}

fn save_and_build_result(
    parsed: ParsedCookieInput,
    env_file: Option<&Path>,
    cwd: &Path,
) -> Result<AuthApplyResult, String> {
    let env_path = resolve_env_file_path(env_file, cwd);
    save_cookie_to_env_file(&env_path, &parsed.cookie_header)?;
    Ok(AuthApplyResult {
        cookie_header: parsed.cookie_header,
        env_path,
        cookie_count: parsed.cookie_count,
        has_secure_1psid: parsed.has_secure_1psid,
        wrapped_bare_value: parsed.wrapped_bare_value,
    })
}

/// Applies `--auth` from either an inline argument (`Some("<cookie>")`), explicit stdin (`Some("-")`),
/// or bare `--auth` (`None`, which prompts interactively on a TTY or reads piped stdin).
/// Parses the cookie, saves it to `.env` (or `--env-file`), and returns the normalized result.
pub fn apply_auth_flag(
    auth_arg: Option<&str>,
    env_file: Option<&Path>,
    cwd: &Path,
) -> Result<AuthApplyResult, String> {
    let raw = match auth_arg {
        None | Some("-") => read_cookie_from_stdin()?,
        Some(inline) => inline.to_string(),
    };
    let parsed = resolve_cookie_input(&raw, cwd)?;
    save_and_build_result(parsed, env_file, cwd)
}

/// Testable variant of [`apply_auth_flag`] that reads from an explicit `BufRead` when reading stdin.
pub fn apply_auth_flag_with_reader<R: BufRead>(
    auth_arg: Option<&str>,
    env_file: Option<&Path>,
    cwd: &Path,
    reader: &mut R,
) -> Result<AuthApplyResult, String> {
    let raw = match auth_arg {
        None | Some("-") => {
            let mut buf = String::new();
            reader
                .take((MAX_STDIN_COOKIE_BYTES + 1) as u64)
                .read_to_string(&mut buf)
                .map_err(|e| format!("Failed reading cookie from input: {e}"))?;
            if buf.len() > MAX_STDIN_COOKIE_BYTES {
                return Err("Cookie input exceeds 1 MiB size limit.".to_string());
            }
            buf
        }
        Some(inline) => inline.to_string(),
    };
    let parsed = resolve_cookie_input(&raw, cwd)?;
    save_and_build_result(parsed, env_file, cwd)
}
