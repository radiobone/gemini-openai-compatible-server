# Gemini Web Protocol Specification (HAR Analysis)

> **Scope:** Protocol reverse-engineering derived from the captured Chrome WebInspector HAR (`HAR 1.2`, 30 total entries, captured `2026-12-19T04:21:54Z` – `04:24:05Z`) plus read-only live verification checks (`GET https://gemini.google.com/app`) from Rust (`rustc 1.93.1`, `reqwest 0.12` + `rustls-tls` + `h2`).
>
> **Security & Redaction:** All session tokens (`at`/`SNlM0e`, `f.sid`, opaque BotGuard/checkpoint tokens), cookies, auth parameters, emails, account IDs, and IP geolocation fields have been redacted from this document.

---

## 1. Executive Summary & Critical Findings

1. **Sanitized HAR — Zero Cookies Present (Action Required for Live Auth):**
   - An exhaustive audit of all 30 HAR entries (`request.cookies`, `response.cookies`, `request.headers`, `response.headers`, and full-text scan) confirms **0 cookies** and **0 `Cookie` / `Set-Cookie` / `Authorization` headers** exist anywhere in the HAR.
   - Chrome DevTools (`Chrome/159.0.0.0`) strips sensitive HTTP headers by default unless *"Export HAR (with sensitive data)"* is explicitly enabled.
   - Chrome's default sanitizer does **not** strip URL-encoded POST bodies, so `at` (`SNlM0e`) is present in the 12 `gemini.google.com` POST form bodies, and `auth` (`SAPISID1PHASH`) appears in `play.google.com/log` query strings — neither is sufficient by itself without browser session cookies (`__Secure-1PSID`, etc.).
   - **Live unauthenticated check (`GET https://gemini.google.com/app`):** Returns `200 OK` with `window.WIZ_global_data` containing `cfb2h` (`bl`) and `FdrFJe` (`f.sid`), and sets `NID` + `COMPASS` cookies, **but `SNlM0e` is absent** (`S06Grb` is `""`, `oPEP7c` is absent) without authenticated Google cookies.
   - **Multi-account URL prefix:** The HAR was captured on Google account slot **1** (`/u/1/`), not default slot `0` (`/app`). The server implementation must support configurable `authuser` index (`/app` when `0` or unset, `/u/<n>/app` and `/u/<n>/_/BardChatUi/...` when `n > 0`).

2. **Large Response Header Gotcha (>16 KiB HTTP/2 & HTTP/1.1 Headers):**
   - `GET https://gemini.google.com/app` returns response headers exceeding **16 KiB** (`16,384` bytes), which triggers default client header-list limits across runtimes:
     - **Rust (`reqwest 0.12` + `h2`):** Default `h2` `SETTINGS_MAX_HEADER_LIST_SIZE` is `16,384` bytes, causing live `GET https://gemini.google.com/app` to fail with `http2 error: stream error detected: unspecific protocol error detected`.
     - **Fix verified live (`rustc 1.93.1`):** Configuring `reqwest::Client::builder().http2_max_header_list_size(max_header_size.clamp(65_536, u32::MAX as usize) as u32)` (default `65,536` bytes) resolves the HTTP/2 protocol error cleanly and returns `200 OK` (~915 KiB Brotli-decoded HTML, `cfb2h="boq_gemini-web-uiserver_20261218.13_p0"`, `FdrFJe` present, `COMPASS`/`NID` cookies captured).
     - *(Note: the same >16 KiB header block also overflows default HTTP/1.1 16 KiB parsers unless `max_header_size >= 65536` is configured, and is regression-tested against >21 KiB headers in `tests/gemini.rs` and `tests/e2e.rs`.)*

3. **Single User Message Captured:**
   - The HAR contains **exactly one** chat generation turn (`Entry 1`, `StreamGenerate`):
     - User prompt: `"hello"`
     - Model ID: `"56fdd199312815e2"` (server codename `"Helium"`, default fast/non-thinking mode)
     - Gemini response: `"Hello! How can I help you today?"`

---

## 2. Complete Request Inventory

### 2.1 All `gemini.google.com` Requests (13 of 30 HAR Entries)

Every `gemini.google.com` POST uses `Content-Type: application/x-www-form-urlencoded;charset=utf-8` and returns `200 OK` with `Content-Type: application/json; charset=utf-8`, `Content-Encoding: br`, and `Content-Disposition: attachment; filename="response.bin"`.

| Entry | Timestamp (UTC) | Method | Status | Path | Key Query Params | Role / Notes |
|---:|---|---:|---:|---|---|---|
| 0 | `04:21:54.817Z` | `GET` | `0` | `/u/1/_/BardChatUi/manifest.json` | `authuser=1` | PWA manifest fetch (aborted/cached before completion) |
| **1** | `04:21:59.926Z` | **`POST`** | **`200`** | **`/u/1/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate`** | `bl`, `f.sid`, `hl=en`, `pageId=none`, `_reqid=2684003`, `rt=c` | **Primary chat generation RPC.** Sends `"hello"`, streams 9 frames (16,999 bytes, 3,405 ms total). |
| 4 | `04:22:00.220Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=PCck7e`, `source-path=/u/1/app`, `_reqid=2784003`, `rt=c` | Fired 294 ms after `StreamGenerate` starts, passing `["r_838625cd81dfccde"]`. Returns `[]`. Response metadata/status check. |
| 6 | `04:22:02.559Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=VxUbXb`, `source-path=/u/1/app/92adcfe062512f57`, `_reqid=2884003`, `rt=c` | Payload `[]`, returns `[null,null,null,0,null,null,0,false,false]`. UI entitlement/quota/feature status poll. |
| 7 | `04:22:02.614Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=ESY5D`, `source-path=/u/1/app/92adcfe062512f57`, `_reqid=2984003`, `rt=c` | Payload `[null,[5]]`, returns `[[null,null,null,null,true]]`. Periodic session/extension state check (~30 s interval). |
| 8 | `04:22:02.789Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=VxUbXb`, `source-path=/u/1/app/92adcfe062512f57`, `_reqid=3084003`, `rt=c` | Repeat of `VxUbXb` (UI component refresh). |
| 9 | `04:22:03.288Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=aPya6c`, `source-path=/u/1/app/92adcfe062512f57`, `_reqid=3184003`, `rt=c` | Payload `[]`, returns `[false,0,[]]`. Includes model ID `"56fdd199312815e2"` in `x-goog-ext-525001261-jspb` (model quota/rate-limit status). |
| 10 | `04:22:03.321Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=VxUbXb`, `source-path=/u/1/app/92adcfe062512f57`, `_reqid=3284003`, `rt=c` | Repeat of `VxUbXb`. |
| 11 | `04:22:03.341Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=VxUbXb`, `source-path=/u/1/app/92adcfe062512f57`, `_reqid=3384003`, `rt=c` | Repeat of `VxUbXb`. |
| 15 | `04:22:03.841Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=aPya6c`, `source-path=/u/1/app/92adcfe062512f57`, `_reqid=3484003`, `rt=c` | Repeat of `aPya6c` (with model ID `"56fdd199312815e2"`). |
| 17 | `04:22:28.288Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=I4z33b`, `source-path=/u/1/app/92adcfe062512f57`, `_reqid=3584003`, `rt=c` | Payload `[]`, returns `[]`. Background UI sync (notifications/items). |
| 18 | `04:22:28.295Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=ESY5D`, `source-path=/u/1/app/92adcfe062512f57`, `_reqid=3684003`, `rt=c` | Periodic `ESY5D` poll. |
| 25 | `04:23:00.665Z` | `POST` | `200` | `/u/1/_/BardChatUi/data/batchexecute` | `rpcids=ESY5D`, `source-path=/u/1/app/92adcfe062512f57`, `_reqid=3784003`, `rt=c` | Periodic `ESY5D` poll. |

> **Implementation note:** None of the `batchexecute` calls (`PCck7e`, `VxUbXb`, `ESY5D`, `aPya6c`, `I4z33b`) are required for core chat completion; only session bootstrap (`GET /app` or `/u/<n>/app`) and `POST .../StreamGenerate` are needed for OpenAI-compatible chat completions.

### 2.2 Non-`gemini.google.com` Requests (17 of 30 HAR Entries — Ignorable for Proxy)

| Host | Count | Entries | Role |
|---|---:|---|---|
| `play.google.com/log` | 12 | 2, 5, 14, 16, 20–24, 26–27, 29 | Client-side Clearcut telemetry/impression beacons (all status `0`). Not needed by proxy. |
| `gemini.gstatic.com/_/mss/...` | 4 | 3, 12, 13, 19 | Lazy-loaded Closure JS chunks (`m=C0Qatc`, `v6p8ad`, `KkfGCf`, `nGS0Pc`). Not needed by proxy. |
| `signaler-pa.clients6.google.com/punctual/multi-watch/channel` | 1 | 28 | CORS `OPTIONS` preflight for Google push notifications channel. Not needed by proxy. |

---

## 3. Authentication & Session Bootstrap

### 3.1 Required Cookies

Because Chrome DevTools stripped `Cookie` headers from the HAR, cookie values are **not** in the HAR. For an authenticated Gemini Web session on `gemini.google.com`, Google authenticates via first-party session cookies on `.google.com`:

- **Core auth cookies (required for logged-in sessions):**
  - `__Secure-1PSID` — Primary Google 1P authenticated session cookie (mandatory).
  - `__Secure-1PSIDTS` — Rotating timestamped session cookie (frequently required by Google accounts to keep `SNlM0e` valid; rotates periodically via `Set-Cookie` or Google's `RotateCookies` endpoint).
  - `__Secure-1PSIDCC` — Session consistency/CSRF cookie (recommended when available).
- **Supporting cookies (useful if exporting a full browser cookie string):**
  - `NID` (also issued automatically by `GET https://gemini.google.com/app`), `AEC`, `SID`, `HSID`, `SSID`, `APISID`, `SAPISID`, `__Secure-1PAPISID`, `__Secure-3PSID`, `__Secure-3PSIDTS`, `__Secure-3PSIDCC`, `COMPASS`.
- **Recommended server configuration design:**
  - Accept **either** a full `Cookie` header string (e.g., `GEMINI_COOKIE` or cookie file path) **or** individual cookie env vars (`GEMINI_SECURE_1PSID`, `GEMINI_SECURE_1PSIDTS`, `GEMINI_SECURE_1PSIDCC`), plus optional `GEMINI_AUTHUSER` (`0` by default; `1` matches `/u/1/` from the HAR).
  - Persist any `Set-Cookie` updates returned by `gemini.google.com` in an in-memory cookie jar across requests.
  - **Never** log cookie values, `SNlM0e`/`at` tokens, `f.sid`, or account identifiers (`oPEP7c`, `S06Grb`).

### 3.2 Dynamic Token Bootstrap (`GET /app` or `GET /u/<n>/app`)

Before calling `StreamGenerate`, the client performs an authenticated `GET` to:
- Default account (`authuser = 0`): `https://gemini.google.com/app`
- Secondary account (`authuser = N`): `https://gemini.google.com/u/<N>/app`

The HTML response embeds a `window.WIZ_global_data = { ... };` JSON object. Verified live against `GET https://gemini.google.com/app` (`200 OK`, ~905 KiB HTML):

| `WIZ_global_data` Key | Target Field | Live Unauthenticated Check | Format / Role |
|---|---|---|---|
| `SNlM0e` | Form field `at` | **Absent** (requires valid session cookies) | XSRF/session token. Observed in HAR POST bodies as `<28-char token>:<13-digit ms epoch>` (length 42). Identical across all 12 POSTs in the HAR. |
| `cfb2h` | Query param `bl` | Present: `"boq_gemini-web-uiserver_20261218.08_p0"` | Frontend build label (HAR had `...20261218.05_p0`). |
| `FdrFJe` | Query param `f.sid` | Present (20-char signed integer string) | Per-session numeric ID (HAR had 19-char signed integer, constant across all 12 POSTs). |
| `eptZe` / `Im6cmf` | URL path prefix | Present: `"/_/BardChatUi/"` / `"/_/BardChatUi"` | Base path prefix (`"/u/<N>/_/BardChatUi/"` for multi-account). |
| `oPEP7c` / `S06Grb` | *(Do not log)* | Absent / `""` when logged out | Authenticated user email / Gaia ID — can be checked only as a boolean `loggedIn` indicator, never logged. |

**Extraction regexes (safe against whitespace/order variations):**
```js
const snlm0e = html.match(/"SNlM0e"\s*:\s*"([^"]+)"/)?.[1];
const bl     = html.match(/"cfb2h"\s*:\s*"([^"]+)"/)?.[1];
const fSid   = html.match(/"FdrFJe"\s*:\s*"([^"]+)"/)?.[1];
```

If `snlm0e` is missing after `GET /app`, the session cookies are missing, expired, or redirected to Google sign-in — fail fast with a clear, secret-free authentication error.

### 3.3 Required HTTP Headers

Observed on `Entry 1` (`StreamGenerate`):

| Header | Value Observed in HAR | Requirement / Notes |
|---|---|---|
| `content-type` | `application/x-www-form-urlencoded;charset=utf-8` | **Required.** |
| `x-same-domain` | `1` | **Required** by Google Boq XSRF checks. |
| `origin` | `https://gemini.google.com` | **Required.** |
| `referer` | `https://gemini.google.com/` | **Required.** |
| `accept` | `*/*` | Recommended. |
| `accept-language` | `en-US,en;q=0.9` | Recommended. |
| `user-agent` | Chrome desktop UA (e.g., `Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/... Safari/537.36`) | Recommended. |
| `cookie` | *(Stripped in HAR)* | **Required** for authenticated session (`__Secure-1PSID`, etc.). |
| `x-goog-ext-525001261-jspb` | See §3.4 below | **Required for model selection** (carries model ID `"56fdd199312815e2"` at index `4`). |
| `x-goog-ext-525005358-jspb` | `["<REQUEST_UUID>",1]` | Observed on `StreamGenerate` only; UUID matches `f.req[1][59]`. |
| `x-goog-ext-73010989-jspb` | `[0]` | Observed on all `gemini.google.com` POSTs. |
| `x-goog-ext-73010990-jspb` | `[0,0,0]` | Observed on `StreamGenerate` only. |

### 3.4 `x-goog-ext-525001261-jspb` Structure (Model & Client Metadata Header)

29-element JSPB JSON array observed on `Entry 1` (`StreamGenerate`):

| Index | Observed Value (Redacted) | Meaning |
|---:|---|---|
| `0` | `1` | Header/client version flag |
| `4` | `"56fdd199312815e2"` | **Selected Gemini model ID** (`null` on non-model `batchexecute` RPCs; also sent on `aPya6c` quota check; echoed back in response `inner[39]`) |
| `6` | `"en"` | UI locale |
| `7` | `0` | Mode flag |
| `8` | `[4,33,22,5,6,8,16,19,20,38,41,50,43,52]` | Supported client feature/card IDs |
| `11` | `2` | Client surface enum |
| `14`, `15` | `1`, `1` | Feature flags |
| `16` | `"<CLIENT_SESSION_UUID>"` | Per-tab uppercase UUID (reused across requests in one session) |
| `17` | `["boq_gemini-web-uiserver_20261218.05_p0",null,null,null,[1]]` | Build label (`bl`) + capability flag |
| `19` | `[[<uptimeSec>,<uptimeNanos>],[<epochSec>,<epochNanos>],"<IANA_TZ>"]` | Monotonic page uptime, wall-clock timestamp, and IANA timezone |
| `27` | `"<IANA_TZ>"` | IANA timezone string |
| `28` | `[1,null,null,null,1]` | Client flags |

> **Minimal model-selection header:** Known Gemini Web clients also accept the minimal form `[1,null,null,null,"<model_id>",null,null,0,[4],null,null,2]` (or omitting index 4 for account default), while sending the full structure observed above mirrors the browser most faithfully. Note that `"56fdd199312815e2"` was verified to still appear in live `GET https://gemini.google.com/app` HTML.

---

## 4. Chat Generation Request (`StreamGenerate`)

### 4.1 Endpoint & Query Parameters

```http
POST https://gemini.google.com[/u/<authuser>]/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?bl=<bl>&f.sid=<f.sid>&hl=en&pageId=none&_reqid=<reqid>&rt=c
```

| Query Param | Observed Value / Pattern | Notes |
|---|---|---|
| `bl` | `boq_gemini-web-uiserver_20261218.05_p0` | Dynamic from `WIZ_global_data.cfb2h`. |
| `f.sid` | `<REDACTED_SIGNED_INT>` (19–20 digits) | Dynamic from `WIZ_global_data.FdrFJe`. |
| `hl` | `en` | Language tag. |
| `pageId` | `none` | Static `"none"` (standard chat page). |
| `_reqid` | `2684003` (then `2784003`, `2884003`, ...) | Monotonic counter: random 4–7 digit seed, incremented by **`+100000`** on every subsequent RPC in the session. |
| `rt` | `c` | Chunked/streaming response mode (`c` = chunked length-prefixed frames). |

### 4.2 Form Body (`application/x-www-form-urlencoded;charset=utf-8`)

Exactly two form fields:
- `f.req` — URL-encoded JSON outer array: `[null, "<stringified inner JSON array>"]`
- `at` — URL-encoded `SNlM0e` XSRF token (`<REDACTED_AT>`).

### 4.3 Nested `f.req` Inner JSON Array Structure

Outer `f.req`:
```json
[null, "<JSON.stringify(inner)>"]
```

Observed `inner` array in `Entry 1` has **99 elements** (`indices 0..98`; omitted indices below are `null`):

| Index | Observed Value (Redacted) | Meaning & Usage |
|---:|---|---|
| **`0`** | `["hello", 0, null, null, null, null, 0]` | **Prompt tuple:** `[0]` = user prompt string; `[1]` = input type (`0` = text); `[2]` = attachments/images array (`null` when text-only; uploaded image refs go here as `[[[url, 1], filename]]`); `[6]` = `0`. |
| **`1`** | `["en"]` | Locale array. |
| **`2`** | `null` | **Conversation context tuple.** `null` (or `["", "", ""]`) starts a **new chat**. For **multi-turn continuation**, pass `["c_<convId>", "r_<respId>", "rc_<choiceId>"]` (returned by the previous turn). |
| `3` | `"<OPAQUE_CLIENT_TOKEN>"` | 2,011-char `!`-prefixed URL-safe base64 browser integrity/BotGuard token. Server-side programmatic clients normally pass `""` or `null` (verify during live testing whether empty string is accepted on this build). |
| `4` | `"<32-HEX-NONCE>"` | 32-char lowercase random hex request ID (128-bit). |
| `6` | `[1]` | Flag array. |
| `7` | `1` | Flag. |
| `10` | `1` | Flag. |
| `11` | `0` | Flag. |
| `15` | `[null,null,null,null,null,null,[539]]` | Client experiment/surface config. |
| `17` | `[[0]]` | Grounding/tool selection flag (`[[0]]` = default). |
| `18` | `0` | Temporary chat / mode flag (`0` = standard). |
| `22` | `[null,null,null,null,null,null,null,[1,null,null,null,1]]` | Client flags. |
| `27` | `1` | Streaming/feature flag. |
| `30` | `[4,52,27,28,48,16,19,12,41]` | Enabled tool/extension capability IDs. |
| `49`, `53` | `0`, `0` | Flags. |
| `59` | `"<REQUEST_UUID>"` | Per-request uppercase UUID; matches `x-goog-ext-525005358-jspb[0]`. |
| `61` | `[]` | Empty list (attachments/context items). |
| `68` | `2` | Client version/mode enum. |
| `79`, `80`, `91`, `98` | `1`, `1`, `1`, `1` | Feature flags. |
| `96` | `0` | Flag. |

> **Minimal vs Full `f.req`:** Historically Gemini Web accepts a compact 3-element inner array `[[prompt], ["en"], [cid, rid, rcid]]` (or `[ [prompt, 0, null, null, null, null, 0], ["en"], context ]`), but building the full template (with `inner[3] = ""` or `null`, fresh random 32-hex `inner[4]`, and fresh UUID at `inner[59]` matching `x-goog-ext-525005358-jspb[0]`) is easy and stays closest to what the `20261218` web client sends.

### 4.4 Multi-Turn Continuation Behavior

- **New conversation:** `inner[2] = null` (or `["", "", ""]`). Gemini creates a new conversation and returns `c_<16-hex>`, `r_<16-hex>`, and `rc_<16-hex>` in the streaming response (and in browser UI, navigates `source-path` from `/u/1/app` to `/u/1/app/<16-hex>`).
- **Continuing a conversation:** Subsequent `StreamGenerate` calls pass `inner[2] = ["c_<16-hex>", "r_<16-hex>", "rc_<16-hex>"]` using the IDs from the immediately preceding turn.
- **Mapping OpenAI stateless `messages[]`:**
  - OpenAI `/v1/chat/completions` sends the entire message array (`system`, `user`, `assistant`) on every request without Gemini IDs.
  - **Recommended strategy:**
    1. **Single-turn / fallback (always works):** If only one user message (or no cached prefix match), serialize system + conversation history cleanly into the prompt (for a single user message with no system prompt, send the raw user message verbatim so exact prompts like `"hello"` match 1:1!).
    2. **Optional multi-turn session cache:** Keyed by `(model, hash of message prefix)` storing `{ cId, rId, rcId }` in an LRU cache (with TTL); when a new request's `messages[0..-2]` matches a prior completed turn, pass `[cId, rId, rcId]` in `inner[2]` and send only the latest user message in `inner[0][0]`. Fall back gracefully to serialized history if continuation fails.

---

## 5. Streaming Response Wire Format (`rt=c`)

### 5.1 Framing Grammar (Byte-Exact Verification)

Every `StreamGenerate` and `batchexecute` response uses Google's anti-XSSI chunked framing:

```text
)]}'\n
\n
<N_0>\n
<JSON_FRAME_0>\n
<N_1>\n
<JSON_FRAME_1>\n
...
<N_k>\n
<JSON_FRAME_k>\n
```

**Exact length rule verified across all 12 `gemini.google.com` responses (29/29 frames):**
- The response starts with the 6-byte anti-XSSI prefix `")]}'\n\n"`.
- Each frame begins with a decimal length line `<N>\n`, followed by a single-line JSON array `<JSON>\n`.
- **`N === payloadLength + 2` on every single frame.** That is, `N` measures the exact span **from the `\n` immediately after `<N>` through the trailing `\n` after `<JSON>`**: `1 + len(<JSON>) + 1`.
- Verification on `Entry 1`:
  `6 + (3+177) + (4+5431) + (4+5431) + (4+5447) + (3+121) + (3+133) + (3+137) + (2+60) + (2+28) = 16999` bytes — matching the exact response byte length (`16999`) AND the final terminator frame `[["e",10,null,null,16999]]`.

**Streaming parser guidance:**
- Because `<JSON>` is always serialized as single-line JSON (all embedded newlines inside text are escaped as `\n` two-character sequences), an **incremental line-delimited parser** (strip leading `)]}'`, ignore blank lines, read `<N>` line, then read the following complete line and `JSON.parse()` it) avoids any UTF-8 byte vs UTF-16 code-unit length edge cases on emojis/CJK while streaming frames immediately as HTTP chunks arrive.
- As a safeguard against any hypothetical multi-line frame, if a non-empty line after `<N>` does not parse as JSON yet, buffer subsequent lines until `JSON.parse()` succeeds.

### 5.2 Outer Envelope & `wrb.fr` Unwrapping

Each parsed `<JSON_FRAME>` is an array of envelope tuples:

- **Data envelope (`wrb.fr`):**
  ```json
  ["wrb.fr", null, "<stringified inner JSON>", ...]
  ```
  - For `StreamGenerate`, `envelope[1]` is `null` and `envelope[2]` is a JSON-encoded string (parse with `JSON.parse(envelope[2])`).
  - For `batchexecute`, `envelope[1]` is the RPC ID (e.g. `"ESY5D"`).
- **Control / telemetry envelopes:**
  - `["di", <serverLatencyMs>]` — server processing duration in ms (`3344` in `Entry 1`).
  - `["af.httprm", <latencyMs>, "<rpcTraceId>", <codeOrFlag>]` — Boq HTTP response metadata.
  - `["e", <totalEnvelopeCount>, null, null, <totalResponseBytes>]` — **End-of-stream marker** (`["e", 10, null, null, 16999]` in `Entry 1`: 10 total envelope items across 9 frames, 16,999 total bytes).
- **Error envelopes (defensive handling — not triggered in HAR):**
  - `wrb.fr` with `envelope[2] === null` and a non-null error array at `envelope[5]` (e.g. `[errorCode]` such as `1013`/`1037`/`1050` for rate limit, invalid model, or auth/abuse rejection).
  - Non-200 HTTP status (`400`, `401`, `403`, `429`) or `Content-Type: text/html` (redirect to Google login).

### 5.3 Frame-by-Frame Trace of `Entry 1` (`StreamGenerate`)

| Frame | Declared Len | Line Len | Envelope Tag(s) | Inner JSON Summary |
|---:|---:|---:|---|---|
| 0 | `177` | `175` | `wrb.fr` | Ack frame: `inner[1] = ["c_92adcfe062512f57","r_838625cd81dfccde"]`; `inner[2] = {"18":"r_838625cd81dfccde","21":["<REDACTED>"],"44":true}`. No candidates yet. |
| 1 | `5431` | `5429` | `wrb.fr` | **Content frame #1 (in-progress):** `cand[0] = "rc_5524e05b56ddeea7"`, `cand[1] = ["Hello! How can I help you today?"]`, `cand[8] = [1]`, `inner[14] = false`, `inner[39] = "56fdd199312815e2"`, `inner[42] = "Helium"`. |
| 2 | `5431` | `5429` | `wrb.fr` | **Content frame #2 (identical snapshot to Frame 1):** proves frames carry **cumulative** text, not deltas. |
| 3 | `5447` | `5445` | `wrb.fr` | **Content frame #3 (final content snapshot):** identical text; `cand[8]` transitions `[1] → [2]`, `inner[14]` transitions `false → true`, `inner[63] = 1` added. |
| 4 | `121` | `119` | `wrb.fr` | Metadata frame: `inner[2] = {"11":["Friendly Greeting"],"44":true}` (auto-generated chat title). |
| 5 | `133` | `131` | `wrb.fr` | Metadata frame: `inner[2] = {"26":"<REDACTED_CHECKPOINT>","44":true}`. |
| 6 | `137` | `135` | `wrb.fr` | Metadata frame: `inner[2] = {"44":true,"46":["c_92adcfe062512f57",""],"52":[]}`. |
| 7 | `60` | `58` | `di`, `af.httprm` | Server latency `3344 ms` and Boq RPC metadata. |
| 8 | `28` | `26` | `e` | Stream end: `["e", 10, null, null, 16999]`. |

### 5.4 Inner JSON Paths (`inner = JSON.parse(envelope[2])`)

| Path | Example / Observed Value | Semantics |
|---|---|---|
| `inner[1][0]` | `"c_92adcfe062512f57"` | Conversation ID (`c_<16-hex>`). |
| `inner[1][1]` | `"r_838625cd81dfccde"` | Response ID (`r_<16-hex>`). |
| `inner[2]` | `{"11": ["Friendly Greeting"], ...}` or `null` | Metadata map on non-candidate frames (title at `"11"`, ack/checkpoint tokens at `"21"`/`"26"`). |
| `inner[4]` | `Array<Candidate>` (absent on metadata frames) | Candidate list; primary candidate is `inner[4][0]`. |
| `inner[4][0][0]` | `"rc_5524e05b56ddeea7"` | Candidate / choice ID (`rc_<16-hex>`). |
| **`inner[4][0][1][0]`** | `"Hello! How can I help you today?"` | **Cumulative assistant response text** (array of text parts; join or take `[0]`). **NOT a delta!** |
| `inner[4][0][4]` | `null` | Web image attachments array when present (`null` in HAR). |
| `inner[4][0][8]` | `[1]` (streaming) → `[2]` (finished) | Candidate generation state enum (`1` = streaming, `2` = complete). |
| `inner[4][0][9]` | `"en"` | Detected response language. |
| `inner[4][0][12]` | `[null,null,null,null,null,null,null,[]]` | Citations / generated media / rich card container (empty in HAR). |
| `inner[4][0][37]` | `[]` | Thinking / reasoning text slot (`[]` on non-thinking models; on thinking models, `inner[4][0][37]?.[0]?.[0]` holds cumulative thought text). |
| `inner[5]` | `["<REDACTED_LOCATION>", ...]` | **PII — IP geolocation string + Maps tile URL. Never log or forward!** |
| `inner[14]` | `false` → `true` | Turn completion boolean (`true` on final candidate frame). |
| `inner[24]` | `Array(10)` | Internal safety / topic / intent classifier scores. |
| `inner[26]` | `[[[[null,[null,0,"Hello! How can I help you today?"]]]]]` | Structured rich-text mirror of `cand[1][0]`. |
| `inner[39]` | `"56fdd199312815e2"` | Model ID that served the response. |
| `inner[42]` | `"Helium"` | Internal model codename. |
| `inner[44]` | `[[[[1004,"Longer",...],[1005,"Shorter",...],[1001,"Try again",...]]]]` | UI follow-up action chips. |
| `inner[63]` | `1` (present only on Frame 3) | Final candidate chunk indicator. |

### 5.5 Cumulative-to-Delta Conversion for OpenAI SSE (`stream: true`)

Because `inner[4][0][1][0]` repeats the entire cumulative text on every candidate frame (confirmed by Frames 1, 2, and 3):
- Maintain `let emittedText = "";` per stream.
- On each frame with `typeof text === "string"`:
  1. If `text === emittedText`: emit nothing (skips duplicate snapshots like Frames 2 & 3).
  2. If `text.startsWith(emittedText)`: emit `delta = text.slice(emittedText.length)` and set `emittedText = text`.
  3. If Gemini rewrites/reformats an earlier prefix mid-stream (`!text.startsWith(emittedText)`): if `text.length > emittedText.length`, find the longest common prefix and emit the new suffix cleanly (never emit duplicate full text or crash).
- Apply the same cumulative-to-delta logic to `inner[4][0][37]?.[0]?.[0]` if thinking/reasoning content is present (exposing via `delta.reasoning_content` if enabled, or omitting when empty).
- Emit OpenAI `finish_reason: "stop"` once the stream reaches `inner[14] === true` / `cand[8]?.[0] === 2` / `["e", ...]` (and EOF), followed by `data: [DONE]\n\n`.

---

## 6. Chronological List of All User Messages in the HAR

There is **1** user message in the entire HAR (single-turn conversation; 33 other `c_...` IDs appear only in `play.google.com/log` sidebar impression telemetry, with zero additional `StreamGenerate` calls or `r_`/`rc_` IDs).

| # | Timestamp (UTC) | Conversation | Account Slot | Model / Mode | Exact User Prompt | Gemini Response Summary |
|---:|---|---|---|---|---|---|
| 1 | `2026-12-19T04:21:59.926Z` | New chat → `c_92adcfe062512f57` (auto-titled `"Friendly Greeting"`, single turn) | `/u/1/` | `"56fdd199312815e2"` (`"Helium"`, default fast non-thinking chat, `hl=en`) | `"hello"` | Exact reply: `"Hello! How can I help you today?"` (`r_838625cd81dfccde`, `rc_5524e05b56ddeea7`, 3,405 ms total, 3 candidate frames + 4 metadata frames + 2 control frames). |

> **Replication target:** Sending `"hello"` via our OpenAI-compatible server (`POST /v1/chat/completions`, both `stream: false` and `stream: true`) must replicate this turn cleanly against live Gemini Web once valid authenticated session cookies are provided.

---

## 7. Local Environment & Rust Implementation Architecture

### 7.1 Local Environment Audit

| Runtime / Tool | Status | Path / Version |
|---|---|---|
| **Rust / Cargo** | Installed (primary runtime) | `/opt/homebrew/bin/rustc`, `/opt/homebrew/bin/cargo` — **`1.93.1`** (`edition = "2021"`) |
| **Node.js** | Installed | `/opt/homebrew/bin/node` — `v25.5.0` |
| **Python 3** | Legacy macOS system Python only | `/usr/bin/python3` — `3.9.6` |

### 7.2 Implementation Stack

- **Rust (`edition = "2021"`, `rustc 1.93.1` / `cargo 1.93.1`):**
  - **HTTP Server:** `axum 0.8` + `tokio 1` + `tower-http 0.6` (CORS), `tokio-util` (`CancellationToken` drop guard for client disconnect propagation), `clap 4` CLI.
  - **Gemini Web Client:** `reqwest 0.12` (`rustls-tls`, `brotli`, `gzip`, `deflate`, `stream`, `http2`, `redirect::Policy::none()`, `http2_max_header_list_size(65_536)`), thread-safe `CookieJar` (`RwLock` with value-redacting `Debug`), `thiserror 2`, `serde`/`serde_json`, `sha2`, `uuid`, `url`.
  - **Streaming & Wire Replay:** Zero-copy incremental UTF-8 stream framing (`futures-core` / `futures-util` / `bytes`) and `brotli 7` compression for byte-exact HAR wire replay.

### 7.3 Crate & Module Layout

```text
Cargo.toml                  # Crate manifest (`gemini-openai-compatible-server`, edition 2021)
src/
  lib.rs                    # Library exports: config, gemini, openai, replay, server
  main.rs                   # Server binary CLI (`clap`), secret-free startup summary, SIGINT/SIGTERM graceful shutdown
  config.rs                 # `.env` / `--env-file` / env / CLI config, 4-tier cookie resolution, HAR authuser auto-detect, `GEMINI_MODEL_MAP`
  gemini/
    mod.rs                  # Public Gemini module re-exports
    http.rs                 # `GeminiHttpClient` (`reqwest` + `http2_max_header_list_size(65_536)`), manual redirect + login-redirect detection, `CookieJar`, `GeminiError`, `redact_secrets`
    session.rs              # `extract_session_from_har`, `parse_wiz_global_data`, single-flight `tokio::sync::Mutex` `GeminiSessionManager` (`/app` & `/u/<n>/app`)
    framing.rs              # Incremental UTF-8-safe `)]}'` + `<N>\n<JSON>\n` + `wrb.fr` parser, `compute_cumulative_delta`, thinking (`cand[37]`), RPC error classification, ignores `inner[5]` PII
    client.rs               # `GeminiWebClient` (`impl GeminiBackend`), 99-el `f.req` & 29-el `x-goog-ext-525001261-jspb`, `_reqid` +100000, LRU `[c_, r_, rc_]` cache + fallback & 1x `SNlM0e` refresh
  openai/
    mod.rs                  # Public OpenAI mapper re-exports
    mapper.rs               # Model alias resolution (`gemini-default` -> `None`), request validation, verbatim single-turn & hashed multi-turn prompt prep, JSON/SSE builders, secret-redacting error formatting
  server.rs                 # `axum` router (`OPTIONS *`, `/health`, `/v1/models`, `/v1/models/{id}`, `/v1/chat/completions` JSON & SSE + `[DONE]`, stop sequences, 2 MiB limit, constant-time Bearer auth)
  replay.rs                 # `HarReplayServer` serving `WIZ_global_data` (>21 KiB headers) & sanitized byte-exact `rt=c` Brotli/plain `StreamGenerate` frames
  bin/
    replicate.rs            # Replication CLI (`cargo run --bin replicate -- --mode auto|live|replay`) validating OpenAI responses & 16 wire-protocol checks
tests/
  gemini.rs                 # 14 unit/integration tests + 1 ignored live read-only `GET /app` test
  server.rs                 # 20 config, mapper, and Axum server unit/integration tests
  e2e.rs                    # 9 full end-to-end tests wiring real `spawn_server` + `GeminiWebClient` + `HarReplayServer`
```
