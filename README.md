# Gemini Web -> OpenAI-Compatible Server (Rust)

An idiomatic, production-grade **Rust** (`axum` + `tokio` + `reqwest`) HTTP proxy that exposes the Gemini Web frontend (`gemini.google.com`) behind standard OpenAI-compatible endpoints (`/v1/models`, `/v1/chat/completions`, streaming SSE & non-streaming JSON).

> Protocol reverse-engineering details (wire framing, headers, `f.req` structure, multi-account routing, and large HTTP response header handling) are documented in [docs/protocol.md](docs/protocol.md).

---

## Install

Requires `curl`, `git`, and Rust `1.89+` (`rustc` / `cargo`, e.g. from [rustup.rs](https://rustup.rs)).

```sh
curl -fsSL https://raw.githubusercontent.com/radiobone/gemini-openai-compatible-server/main/install.sh | sh
```

This clones (or fast-forwards) the repository into `~/.local/share/gemini-openai-compatible-server`, builds `gemini-openai-compatible-server` in release mode with `--locked`, and installs the binary to `~/.local/bin/gemini-openai-compatible-server`. From an existing clone, run `./install.sh` to build and install from that checkout directly.

- **Verify:** Run `gemini-openai-compatible-server --help` (add `~/.local/bin` to `PATH` if needed, or run `~/.local/bin/gemini-openai-compatible-server --help`).
- **Update:** Re-run the install command above to fast-forward the checkout and rebuild the binary.
- **Options:** Pass `--bin-dir DIR` to install into a different directory, or `--help` to show usage:
  ```sh
  curl -fsSL https://raw.githubusercontent.com/radiobone/gemini-openai-compatible-server/main/install.sh | sh -s -- --bin-dir "$HOME/bin"
  ```
- **Uninstall:** Remove the binary, its install receipt, and the managed source checkout:
  ```sh
  rm -rf ~/.local/bin/gemini-openai-compatible-server ~/.local/bin/.gemini-openai-compatible-server.install ~/.local/share/gemini-openai-compatible-server
  ```

---

## Architecture

```text
OpenAI Client / SDK / curl
   │
   │  GET  /v1/models
   │  POST /v1/chat/completions  (stream: false | true)
   ▼
Local Axum HTTP Server (src/server.rs, src/openai/mapper.rs)
   │  - Validates OpenAI request & optional constant-time Bearer OPENAI_API_KEY
   │  - Resolves model aliases (gemini-web, gemini-fast, gemini-helium, gemini-default, 16-hex IDs)
   │  - Maps stateless messages[] -> verbatim single-turn prompt or
   │    multi-turn [c_, r_, rc_] LRU continuation cache
   │  - Cancels upstream streaming cleanly on client disconnect via CancellationToken
   ▼
Gemini Web Protocol Client (src/gemini/{http,session,framing,client}.rs)
   │  1. GET  https://gemini.google.com[/u/<N>]/app
   │     - Handles >21 KiB Google response headers cleanly (rustls + HTTP/1.1 & HTTP/2)
   │     - Extracts dynamic WIZ_global_data tokens: SNlM0e (at), cfb2h (bl), FdrFJe (f.sid)
   │     - Maintains a thread-safe in-memory CookieJar for Set-Cookie rotation & login-redirect detection
   │  2. POST https://gemini.google.com[/u/<N>]/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate
   │     - Streams Brotli/gzip/deflate-decoded rt=c length-prefixed )]}' + <N>\n<JSON>\n frames
   │     - Unwraps wrb.fr envelopes & diffs cumulative text snapshots into clean OpenAI SSE deltas
   │     - Ignores PII fields (inner[5] geolocation) and redacts secrets from all errors/logs
   ▼
Gemini Web Upstream (gemini.google.com or local src/replay.rs HAR wire-replay mock)
```

### Project Layout

```text
Cargo.toml              # Rust 2021 crate (default binary + replicate CLI)
install.sh              # Standalone POSIX sh installer (curl | sh or ./install.sh)
src/
  lib.rs                # Library crate root
  main.rs               # Server CLI entrypoint (clap + --auth + graceful SIGINT/SIGTERM)
  auth.rs               # Interactive/stdin/CLI --auth cookie handler & .env persistence
  config.rs             # .env + env + CLI config loader & cookie resolution
  server.rs             # Axum HTTP server (/health, /v1/models, /v1/chat/completions, CORS)
  replay.rs             # Local HAR wire-replay mock upstream (>21 KiB headers, Brotli rt=c)
  bin/
    replicate.rs        # HAR message replication & protocol verification CLI
  gemini/
    mod.rs              # Public Gemini client & protocol re-exports
    http.rs             # reqwest client, CookieJar, login-redirect detection, secret redaction
    session.rs          # HAR extractor, WIZ_global_data parser, single-flight session manager
    framing.rs          # Incremental )]}' + <N>\n<JSON>\n + wrb.fr parser & cumulative-to-delta diff
    client.rs           # StreamGenerate builder, multi-turn LRU cache, SNlM0e auto-refresh
  openai/
    mod.rs              # OpenAI mapper re-exports
    mapper.rs           # Request validation, prompt/history mapping, JSON & SSE builders
tests/
  gemini.rs             # Gemini Web protocol & client unit/integration tests
  server.rs             # Config, OpenAI mapper, and Axum HTTP server tests
  e2e.rs                # Full end-to-end tests (server + GeminiWebClient + HarReplayServer)
docs/
  protocol.md           # Complete reverse-engineered Gemini Web protocol specification
```

**Requirements:**
- Rust toolchain `1.89+` (`rustc` / `cargo`, tested on `1.93.1`)

---

## Authentication & Credentials

### Why Chrome's Default HAR Export Has Zero Cookies

By default, Chrome DevTools (*"Save all as HAR with content"*) **strips all sensitive HTTP headers** (`Cookie`, `Set-Cookie`, `Authorization`) before writing the `.har` file. Without authenticated Google first-party cookies (`__Secure-1PSID`, `__Secure-1PSIDTS`, etc.), `GET https://gemini.google.com/app` succeeds (`200 OK`) but **omits `SNlM0e`**, so chat generation requests cannot be authenticated.

To run against live `gemini.google.com`, supply cookies using **any of these methods** (resolved in priority order by `src/config.rs`):

#### Option 1 (Simplest): Pass `--auth` (saves to `.env` and starts the server)
Copy your Gemini `Cookie` header from Chrome DevTools → **Network** (or use **Copy as cURL**, a Cookie-Editor JSON export, Netscape `cookies.txt`, or a bare `__Secure-1PSID` value), then pass it after `--auth`:

```bash
# Pass the cookie directly after --auth (saves GEMINI_COOKIE to .env and starts the server)
gemini-openai-compatible-server --auth "__Secure-1PSID=...; __Secure-1PSIDTS=..."
# or with cargo run:
cargo run -- --auth "__Secure-1PSID=...; __Secure-1PSIDTS=..."

# Or omit the value to paste interactively (hidden input, no shell escaping or length truncation):
gemini-openai-compatible-server --auth

# Or pipe directly from your clipboard (macOS) / stdin:
pbpaste | gemini-openai-compatible-server --auth
# or explicitly from stdin:
pbpaste | gemini-openai-compatible-server --auth -
```

`--auth` automatically normalizes `Cookie: ...`, cURL commands, JSON/Netscape exports, tab-separated DevTools rows, `@file` paths, and bare `__Secure-1PSID` values, saves `GEMINI_COOKIE` to `.env` (or `--env-file <path>`) with `0600` permissions when created, and starts the server immediately. On subsequent runs, simply start the server without `--auth` and it will load the saved cookie from `.env`.

#### Option 2: Export HAR *with sensitive data* (`GEMINI_HAR_PATH` / `--har`)
1. In Chrome DevTools → **Network** tab on `https://gemini.google.com`, check **Preserve log**, send a message, then click **Export HAR (with sensitive data)** (enable under DevTools Settings → Preferences → Network → *"Allow to generate HAR with sensitive data"*).
2. Point the server to that local HAR file (never commit `.har` files):
   ```bash
   GEMINI_HAR_PATH=/path/to/gemini-with-cookies.har cargo run
   # or
   cargo run -- --har /path/to/gemini-with-cookies.har
   ```
   The server extracts `gemini.google.com` cookies and auto-detects the `/u/<N>/` account slot from the HAR when `GEMINI_AUTHUSER` is left unset.

#### Option 3: Full `Cookie` Header (`GEMINI_COOKIE`, `.env`, or `GEMINI_COOKIE_FILE`)
1. In Chrome DevTools → **Network** tab on `https://gemini.google.com`, click any `StreamGenerate` or `/app` request and copy the `Cookie` request header value.
2. Put it in a local `.env` file (copied from `.env.example`) or pass via environment / file:
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_COOKIE="__Secure-1PSID=...; __Secure-1PSIDTS=...; ..."
   cargo run
   ```
   Or point `GEMINI_COOKIE_FILE=/path/to/cookies.txt` to a file containing a raw `Cookie` header string, JSON cookie array/object, or Netscape `cookies.txt` export.

#### Option 4: Individual Google 1P Session Cookies (`GEMINI_SECURE_1PSID` + `GEMINI_SECURE_1PSIDTS`)
Copy `__Secure-1PSID` and `__Secure-1PSIDTS` (plus optional `__Secure-1PSIDCC`) from DevTools → **Application** → **Cookies** → `https://gemini.google.com`:
```bash
GEMINI_SECURE_1PSID="<value>" \
GEMINI_SECURE_1PSIDTS="<value>" \
GEMINI_SECURE_1PSIDCC="<optional>" \
cargo run
```

### Multi-Account Support (`GEMINI_AUTHUSER` / `/u/N`)

If your Gemini session uses a secondary signed-in Google account (e.g., `https://gemini.google.com/u/1/app` as captured in the reference HAR), set `GEMINI_AUTHUSER` or pass `--authuser`:

```bash
GEMINI_AUTHUSER=1 cargo run
# or
cargo run -- --authuser 1
```

- `GEMINI_AUTHUSER=0` (default when unset and no HAR overrides it) uses `/app` and `/_/BardChatUi/...`
- `GEMINI_AUTHUSER=1` uses `/u/1/app` and `/u/1/_/BardChatUi/...`

---

## Building & Starting the Server

```bash
# 1. Build optimized release binaries (server + replicate CLI)
cargo build --release

# 2. Save your Gemini cookie to .env and start the server (default: http://127.0.0.1:3000)
cargo run -- --auth "__Secure-1PSID=...; __Secure-1PSIDTS=..."
# or paste interactively (hidden input):
cargo run -- --auth

# 3. On subsequent runs, start directly (loads saved cookie from .env)
cargo run
# or run the release binary directly:
./target/release/gemini-openai-compatible-server --host 127.0.0.1 --port 3000 --authuser 1 --env-file .env
```

Verify health and credential status (never reveals cookie values):
```bash
curl -s http://127.0.0.1:3000/health
# {"status":"ok","authenticated":true,"authuser":1,"har_sanitized":false}
```

### Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `HOST` | `127.0.0.1` | Bind address (keep localhost unless using `OPENAI_API_KEY` + TLS) |
| `PORT` | `3000` | Listening port (`-p` / `--port`) |
| `OPENAI_API_KEY` | *(unset)* | Optional Bearer token enforced on `/v1/*` routes |
| `--auth [<COOKIE>]` | *(unset)* | Priority 0 (CLI): parse cookie, save to `.env` (or `--env-file`), and start server |
| `GEMINI_COOKIE` | *(unset)* | Priority 1: raw `Cookie` header string |
| `GEMINI_COOKIE_FILE` | *(unset)* | Priority 2: path to raw cookie string, JSON, or Netscape cookie file |
| `GEMINI_SECURE_1PSID` | *(unset)* | Priority 3: `__Secure-1PSID` cookie value |
| `GEMINI_SECURE_1PSIDTS` | *(unset)* | Priority 3: `__Secure-1PSIDTS` cookie value |
| `GEMINI_SECURE_1PSIDCC` | *(unset)* | Priority 3: optional `__Secure-1PSIDCC` cookie value |
| `GEMINI_HAR_PATH` | *(unset)* | Priority 4: HAR file exported *with sensitive data* (`--har`) |
| `GEMINI_AUTHUSER` | *(blank → `0` or HAR)* | Google multi-account slot (`0` = `/app`, `N` = `/u/N/app`; `--authuser`) |
| `GEMINI_BASE_URL` | `https://gemini.google.com` | Upstream Gemini origin |
| `GEMINI_LOCALE` | `en` | UI/prompt locale (`hl`) |
| `GEMINI_DEFAULT_MODEL` | `56fdd199312815e2` | Default Gemini 16-hex model ID (`Helium`, fast non-thinking) |
| `GEMINI_STRICT_MODELS` | `false` | Return `404` for unknown model names instead of falling back |
| `GEMINI_MODEL_MAP` | *(unset)* | Optional JSON object of custom alias → Gemini model ID mappings |
| `GEMINI_MAX_HEADER_SIZE` | `65536` | Upstream HTTP header buffer limit in bytes (handles >21 KiB Google headers) |
| `GEMINI_REQUEST_TIMEOUT_MS` | `120000` | Upstream request timeout in ms |
| `LOG_LEVEL` | `info` | Logging verbosity (`debug`, `info`, `warn`, `error`, `silent`) |

Built-in model aliases: `gemini-web`, `gemini-fast`, `gemini-helium`, `56fdd199312815e2`, and `gemini-default` (account default / `null` model ID). Any 16-hex Gemini model ID is also passed through directly.

---

## Usage Examples

### `curl`

**List models:**
```bash
curl -s http://127.0.0.1:3000/v1/models
```

**Non-streaming chat completion:**
```bash
curl -s http://127.0.0.1:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-web",
    "messages": [{"role": "user", "content": "hello"}],
    "stream": false
  }'
```

**Streaming chat completion (SSE):**
```bash
curl -N http://127.0.0.1:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-web",
    "messages": [{"role": "user", "content": "hello"}],
    "stream": true
  }'
```

*(If `OPENAI_API_KEY` is configured, add `-H "Authorization: Bearer $OPENAI_API_KEY"`.)*

### OpenAI Node.js SDK

```js
import OpenAI from 'openai';

const client = new OpenAI({
  baseURL: 'http://127.0.0.1:3000/v1',
  apiKey: process.env.OPENAI_API_KEY || 'local-dev',
});

// Non-streaming
const completion = await client.chat.completions.create({
  model: 'gemini-web',
  messages: [{ role: 'user', content: 'hello' }],
});
console.log(completion.choices[0].message.content);

// Streaming
const stream = await client.chat.completions.create({
  model: 'gemini-web',
  messages: [{ role: 'user', content: 'hello' }],
  stream: true,
});
for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content || '');
}
console.log();
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:3000/v1",
    api_key="local-dev",
)

# Non-streaming
resp = client.chat.completions.create(
    model="gemini-web",
    messages=[{"role": "user", "content": "hello"}],
)
print(resp.choices[0].message.content)

# Streaming
stream = client.chat.completions.create(
    model="gemini-web",
    messages=[{"role": "user", "content": "hello"}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
```

---

## Replicating Captured HAR Messages (`replicate` CLI)

`src/bin/replicate.rs` replays every user message extracted from a HAR file (or the built-in secret-free `"hello"` fixture) against the OpenAI-compatible server, validating `/v1/models`, non-streaming JSON, SSE streaming + `[DONE]`, and (in replay mode) all 16 outgoing Gemini `StreamGenerate` wire-protocol checks.

```bash
# Auto mode: uses live gemini.google.com if cookies are configured,
# otherwise runs local HAR wire-replay mode with a clear notice
cargo run --bin replicate

# Force local wire-replay verification (works offline with zero credentials)
cargo run --bin replicate -- --mode replay

# Force live replication against gemini.google.com (requires valid cookies)
GEMINI_COOKIE="__Secure-1PSID=...; __Secure-1PSIDTS=..." \
GEMINI_AUTHUSER=1 \
cargo run --bin replicate -- --mode live

# Replicate against an already-running local server
cargo run --bin replicate -- --server-url http://127.0.0.1:3000 --model gemini-web

# Replicate a specific HAR file with explicit authuser / model alias
cargo run --bin replicate -- --har /path/to/capture.har --authuser 0 --model gemini-default --mode replay
```

### Running the Test Suite

All tests (Gemini protocol tests, OpenAI server/config/mapper tests, and self-contained end-to-end integration tests using `HarReplayServer`) run locally without network access or external HAR files:

```bash
cargo test
```

---

## Security Practices

- **Never commit secrets or HAR captures:** `.gitignore` ignores `/target`, `.env`, `.env.*` (except `.env.example`), `*.har`, `cookies*.txt`, and `cookies*.json`.
- **Zero secret logging:** Session cookies, `SNlM0e` (`at`) tokens, `f.sid`, and account identifiers (`oPEP7c`, `S06Grb`) are redacted from error messages, logs, and replay request records.
- **PII & trace stripping:** Gemini's `inner[5]` response field (IP geolocation & Maps tile URL), opaque ack/checkpoint tokens (`inner[2]["21"]`/`["26"]`), and HAR `af.httprm` trace IDs are ignored by the client and stripped by `HarReplayServer`.
- **Localhost binding:** The server binds to `127.0.0.1` by default. If exposing on a non-loopback interface, always set `OPENAI_API_KEY` (verified with constant-time comparison) and place the server behind TLS.
- **Cookie rotation & revocation:** Google rotates `__Secure-1PSIDTS` periodically; `CookieJar` merges `Set-Cookie` headers across responses, and if your session expires (`401`), refresh your cookies from an active browser session.
