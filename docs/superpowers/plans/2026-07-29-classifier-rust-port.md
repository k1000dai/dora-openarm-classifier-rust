# dora-openarm-classifier-rust Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. This run executes inline (single session, no handoff) per explicit user instruction to "implement now."

**Goal:** Behavior-compatible Rust port of `enactic/dora-openarm-classifier`: a dora-rs node (`dora-openarm-classifier`) that scores task completion from camera frames via a vision-language scorer, plus a real (non-mock) HTTP server binary (`dora-openarm-classifier-server`) that exposes the same `/health` + `/classify` contract as upstream, backed by a bundled Python sidecar since Qwen3-VL has no Rust/candle/ONNX path.

**Architecture:** Pure-logic library crate (median, position extraction, verdict/latch state machine, rate limiter, config parsing, scorer trait + implementations) with zero dora dependency, exercised by two thin binaries: the dora adapter (`src/bin/dora-openarm-classifier.rs`) and the axum HTTP server adapter (`src/bin/dora-openarm-classifier-server.rs`). Both binaries share a `Scorer` trait with three implementations: `RemoteScorer` (reqwest blocking multipart client to an external server — used by the node's `--server-url` mode), `SidecarScorer` (spawns a bundled Python subprocess running the vendored TOPReward model over a JSON-lines stdin/stdout protocol — used by the node's local mode and by the server binary's real backend), and `MockScorer` (deterministic, gated behind an explicit `--mock` flag, test/dry-run only, never the default).

**Tech Stack:** Rust edition 2024 / rust-version 1.85, `dora-node-api` 0.5.0 (`default-features = false`), `arrow`/`arrow-ipc` pinned to `54.2.1`, `reqwest` (blocking client with `multipart` + `json` features), `axum` 0.8 + `tokio` for the server binary, `serde`/`serde_json` for the sidecar protocol and HTTP JSON bodies. Bundled Python sidecar under `sidecar/` vendors `topreward.py` verbatim (Apache-2.0 attribution preserved) behind a small stdin/stdout JSON-lines wrapper.

## Global Constraints

- Rust edition 2024, rust-version 1.85, crate name `dora-openarm-classifier-rust`, license Apache-2.0, `NOTICE` file with upstream attribution, `README.md`, `rustfmt.toml` (`edition = "2024"`), `.gitignore`, CI using `actions/checkout@v5` pinned to a fixed Rust 1.85 toolchain.
- Exactly two binaries: `dora-openarm-classifier` and `dora-openarm-classifier-server` (via `src/bin/<name>.rs`, auto-discovered by cargo — matches upstream console-script names exactly, per MIGRATION_MATRIX.md §2.6/§5.1).
- `dora-node-api = { version = "0.5.0", default-features = false }`; `arrow = "=54.2.1"`; `arrow-ipc = "=54.2.1"` (exact pins, matching the two existing sibling ports' convention).
- `[lints.rust] missing_docs = "warn"`, `unsafe_code = "forbid"`; `[lints.clippy] all = "warn"`, `pedantic = "warn"` (priority -1 each), matching sibling ports.
- Apache-2.0 header (verbatim upstream wording) on every Rust source file and every vendored/bundled Python file.
- Quality gates, all must pass before commit: `cargo fmt --check`; `cargo clippy --all-targets --all-features -- -D warnings`; `cargo test --all-targets --all-features`; `cargo build --release --all-features`.
- No mock scoring by default anywhere; `--mock` must be an explicit opt-in flag on both binaries, clearly documented as test/dry-run only.
- Do not claim GPU/model-download end-to-end was run — this session has no GPU and does not install the real `torch`/`transformers` stack. State this explicitly in the final report and in the README.

---

## 1. Confirmed upstream behavioral spec (source of truth for every task below)

Captured from `upstream/dora-openarm-classifier/src/dora_openarm_classifier/{main.py,server.py,topreward.py}` (read in full) and empirically verified pyarrow semantics (see §1.6). Every task's tests must assert against this spec, not against a reimplementation-of-convenience.

### 1.1 Node CLI (`main.py:81-119`)

| Flag | Env | Default | Type | Required |
|---|---|---|---|---|
| `--question` | `QUESTION` | none | string | `required = (QUESTION env unset)` — precedence CLI > env > error |
| `--server-url` | `SERVER_URL` | unset | string | no |
| `--window` | `WINDOW` | `"5"` | int | no |
| `--threshold` | `THRESHOLD` | `"0.5"` | f64 | no |
| `--gripper-threshold` | `GRIPPER_THRESHOLD` | `"0.2"` | f64 | no |
| `--classify-hz` | `CLASSIFY_HZ` | `"0.0"` | f64 | no |

Rust port adds one extra, non-upstream flag: `--mock` (no env, bool, default false) — swaps every scorer for `MockScorer`. Document in README as a deliberate addition.

### 1.2 Server CLI (`server.py:73-84`)

`--port` (int, default `8000`, **no env fallback** — confirmed asymmetry vs. node), `--host` (string, default `"127.0.0.1"`, no env), `--model-id` (string, default `None` → falls back to `Qwen/Qwen3-VL-4B-Instruct` inside `TOPRewardScorer`, no env). Rust port adds `--mock` (bool, default false, no env) for the same reason as above.

### 1.3 Startup sequencing (`main.py:120-141`)

`min_interval = 1/classify_hz if classify_hz > 0 else 0.0`. If `--server-url` set: print `Connecting to server: {url}`, `GET {url}/health` timeout 5s — **any non-exception result (including non-2xx) counts as connected**; only network-level errors abort (print two lines, then propagate/exit non-zero). If unset: print `Loading Qwen3-VL ...`, construct the local scorer. Then print `Ready:`, `  window: {window}`, `  threshold: {threshold:.0%}`, `  question: {question}`.

Rust port's local-mode equivalent: since no Qwen3-VL exists in Rust, "loading locally" is implemented honestly as spawning the bundled Python sidecar in-process (not over the network) and blocking on its ready handshake — this is disclosed as the sidecar boundary, not silently faked.

### 1.4 Main loop (`main.py:149-224`)

- `position` (combined 16): unwrap `StructArray.field("qpos")` if struct; extract via the numpy-outer-length semantics in §1.6; split via `[:8]` / `[8:]`; store into `last_right_pos` / `last_left_pos`; `continue` (no output).
- `position_right` / `position_left`: same struct-unwrap, direct assignment (no split), `continue`.
- `image`: rate-limit check (§1.5) → extract raw bytes (`to_numpy().tobytes()`, i.e. the array's bytes verbatim, encoding-agnostic) → score via remote HTTP or local scorer → append to `VecDeque<f64>` bounded at `window` → `agg = numpy_median(scores)` (f64 throughout) → verdict (§1.7) → increment 1-based frame counter `n` (only on a successfully emitted frame) → console log line → `send_output("result", Float32Array[agg as f32], metadata={verdict, frame: n})`.
- Any other event id/type: silently ignored.

### 1.5 Rate limiting (`main.py:120,178-181`)

`classify_hz <= 0` ⇒ no limiting. Otherwise `min_interval = 1/classify_hz` seconds; an `image` event is dropped entirely (no state touched, no output) if `now - last_classify < min_interval` using a monotonic clock; `last_classify` updates only on non-dropped events, before scoring is attempted (so a remote-scoring failure still advances the rate-limit timer).

### 1.6 Position extraction — numpy outer-length quirk (empirically verified, see transcript)

Verified against real pyarrow 21.x in this session:
- A **flat primitive** `Float32Array` behaves as expected: `.to_numpy()` yields a normal N-length array; `[:8]`/`[8:]` slice normally (clipped at bounds, never panics).
- A **List<Float32> or FixedSizeList<Float32>-typed** array (this is what `StructArray.field("qpos")` always is, per the wire contract in `MIGRATION_MATRIX.md` §5.2, and also what a *top-level* List/FixedSizeList "position" array would be) produces, via `.to_numpy(zero_copy_only=False)`, an **object-dtype array whose length equals the row count of the outer array** (i.e. **1**, since these are always single-row struct/list wrappers) — **not** the number of floats inside. Confirmed empirically: `right = last_pos[:8]` on such a length-1 wrapper stays length 1; `left = last_pos[8:]` becomes length 0.
- Consequence: the downstream gate `len(last_right_pos) >= 8 and len(last_left_pos) >= 8` is **only ever satisfiable when positions arrive as flat primitive arrays**. Any struct-wrapped or top-level-List-wrapped position input — combined, right, or left — silently forces the vision-only fallback verdict branch, permanently overwriting whatever flat value was previously latched for that arm. This is a genuine upstream quirk, not a hypothetical edge case, and must be preserved exactly (`position.rs`, task 3).
- Model in Rust: `PositionSample` tracks a `len_for_gate` (flat: actual float count; row-wrapped: the outer array's row count, generalized beyond the always-1 case for correctness) and only exposes gripper-index-7 access when `len_for_gate >= 8` (which is only reachable via the flat variant, but the code must not hardcode that — it must fall out of the general arithmetic, in case a producer ever emits a multi-row wrapper).

### 1.7 Gripper gating / sticky latch (`main.py:194-212`)

Preconditions for the arm-aware branch: `last_right_pos` and `last_left_pos` both present (have been assigned at least once) **and** both have `len_for_gate >= 8`. If not: vision-only fallback, `verdict = SUCCESS if agg >= threshold else FAIL` (never touches the latch).

If preconditions hold: `gr = right[7]`, `gl = left[7]`; `grippers_open = |gr| > gripper_threshold AND |gl| > gripper_threshold` (strict `>`, both required). Latch: `if !latched && grippers_open && agg >= threshold { latched = true }` (note `>=` here, vs. `>` for grippers_open). `verdict = SUCCESS if latched else FAIL`. Latch is **sticky for process lifetime** — never reset, including when a later frame reverts to the vision-only branch (which computes verdict independently of the latch and can print `FAIL` even after a latch, if arm data later becomes unavailable/malformed).

### 1.8 Sliding window median (`main.py:143,192`, numpy semantics)

`VecDeque<f64>` capped at `window` (FIFO eviction on overflow, may be shorter than `window` for the first frames — no padding). `numpy_median`: sort a copy; odd length → middle element; **even length → arithmetic mean of the two middle elements** (numpy-standard, not "pick one"). All arithmetic in f64; only the final `agg` is narrowed to f32 for the Arrow output, never earlier (mirrors `agg = float(np.median(scores))` computing in float64, only `pa.array([agg], type=pa.float32())` narrows).

### 1.9 `--server-url` remote client (`main.py:58-73`)

`POST {server_url}/classify`, `multipart/form-data`: field `question` (text, the parsed question string) + field `threshold` (text, `args.threshold` — sent but inert; a Rust server implementation must accept-and-ignore it) + file field `image` (field name `"image"`, filename **hardcoded** `"image.jpeg"`, content-type **hardcoded** `"image/jpeg"` regardless of actual bytes) = raw image bytes. Timeout: 10s total (connect+read). Non-200 response: log `ERROR: Server returned {status}: {body}` (to stdout, not stderr), drop the frame (no median append, no output, `n` unchanged) — but `last_classify` was already advanced before the request, so the rate-limit timer is unaffected by the failure. On 200: parse JSON, read `.score` (missing key ⇒ hard error/crash in Python; Rust port surfaces this as an error too, not a silently-dropped frame — see task 8 for the exact policy). No retries anywhere.

Startup health check: `GET {server_url}/health` timeout 5s, any non-exception response (including non-2xx) counts as "connected"; only transport-level errors (connection refused, DNS, timeout) cause the two-line error message + process exit with a non-zero status.

### 1.10 Server binary contract (`server.py:53-67`)

`GET /health` → always `200 {"status":"healthy"}`, no dependency on model-load state. `POST /classify` multipart: declared fields `question` (required text) + `image` (required file); an undeclared `threshold` field must be **accepted and ignored**, not rejected with 422. Missing `question`/`image` ⇒ `422` with a validation-error body (FastAPI default shape — the Rust port documents its own equivalent 422 shape rather than byte-matching FastAPI's internal schema, since no client in this system parses the *body* of a 422, only the status code). Success: `200 {"p_yes": f64, "p_no": f64, "score": f64}`. Uncaught scorer error (e.g. corrupt image) ⇒ `500`.

### 1.11 TOPReward scorer boundary (`topreward.py`, full file — out of pure-Rust scope per MIGRATION_MATRIX.md row 22)

Vendored verbatim (Apache-2.0 header preserved, plus an added provenance comment) into `sidecar/topreward.py`, wrapped by a small `sidecar/main.py` stdin/stdout JSON-lines driver (task 9). Not reimplemented in Rust — no candle/ONNX/tch path exists for Qwen3-VL's exact chat-template + smart-resize + next-token-softmax pipeline, and MIGRATION_MATRIX.md explicitly rates a full port XL/not-recommended.

---

## 2. File plan

```
Cargo.toml
rustfmt.toml
.gitignore
LICENSE
NOTICE
README.md
.github/workflows/ci.yml
src/
  lib.rs              # crate docs + re-exports
  median.rs            # numpy_median(&[f64]) -> f64
  position.rs           # PositionSample, extract_position(&ArrayRef) -> Result<...>
  verdict.rs             # LatchState, compute_verdict(...)
  ratelimit.rs             # Clock trait, SystemClock, RateLimiter
  config.rs                 # NodeConfig::parse, ServerConfig::parse (pure, testable)
  scorer/
    mod.rs                    # Scorer trait, ScoreResult, ScorerError
    remote.rs                  # RemoteScorer (reqwest blocking multipart client)
    sidecar.rs                   # SidecarScorer (spawns python3 sidecar/main.py)
    mock.rs                       # MockScorer (--mock only)
  http_server.rs                  # axum router: /health, /classify, generic over Arc<dyn Scorer>
  arrow_io.rs                      # image bytes extraction, result Float32Array + metadata builder
src/bin/
  dora-openarm-classifier.rs        # node adapter
  dora-openarm-classifier-server.rs  # server adapter
sidecar/
  topreward.py                        # vendored verbatim from upstream, Apache-2.0 header + provenance note
  main.py                              # stdin/stdout JSON-lines wrapper (real, functional)
  requirements.txt                      # documents original deps: torch==2.8.*, torchvision==0.23.*, transformers, accelerate, qwen-vl-utils, pillow
  README.md                              # documents the sidecar boundary explicitly
tests/
  median.rs
  position_extraction.rs
  verdict_latch.rs
  ratelimit.rs
  config_precedence.rs
  remote_multipart.rs     # golden multipart fields, via a hand-rolled std::net test HTTP server (dev-dep: none new)
  server_contract.rs       # spawns http_server with MockScorer, asserts /health + /classify JSON/status
  sidecar_protocol.rs       # spawns a fake, torch-free python fixture script to test the IPC framing only
```

---

## 3. Tasks

### Task 1: Crate scaffold

**Files:** `Cargo.toml`, `rustfmt.toml`, `.gitignore`, `LICENSE`, `NOTICE`, `README.md` (stub), `.github/workflows/ci.yml`, `src/lib.rs` (doc comment only).

- [ ] Write `Cargo.toml` with package metadata (name `dora-openarm-classifier-rust`, version `0.1.0` matching upstream, authors `["Enactic, Inc."]`, license `Apache-2.0`, edition `2024`, rust-version `1.85`, repository field), `[lib] name = "dora_openarm_classifier_rust"`, dependencies `arrow = "=54.2.1"`, `arrow-ipc = "=54.2.1"`, `dora-node-api = { version = "0.5.0", default-features = false }`, `eyre = "0.6"`, `reqwest = { version = "0.12", default-features = false, features = ["blocking", "multipart", "json", "rustls-tls"] }`, `serde = { version = "1", features = ["derive"] }`, `serde_json = "1"`, `axum = "0.8"`, `tokio = { version = "1", features = ["rt-multi-thread", "macros", "net", "io-util", "process", "time"] }`, `clap`-free (hand-rolled parsing per task 5's testability requirement); `[lints.rust]`/`[lints.clippy]` blocks matching siblings.
- [ ] Copy `LICENSE` verbatim from `upstream/dora-openarm-classifier/LICENSE`.
- [ ] Write `NOTICE` following the richer `dora-openarm-dummy-rust` template, naming both upstream repo and the vendored `topreward.py` provenance.
- [ ] Write `rustfmt.toml`: `edition = "2024"`.
- [ ] Write `.gitignore`: `/target`, `Cargo.lock` policy — **keep `Cargo.lock` tracked** (binary crate), plus `.DS_Store`.
- [ ] Write `.github/workflows/ci.yml` matching sibling structure exactly but pin `dtolnay/rust-toolchain@stable` → explicit `1.85` toolchain (per task requirement "CI fixed Rust 1.85"), `actions/checkout@v5`.
- [ ] `src/lib.rs`: crate-level doc comment describing the port scope (client + sidecar-backed server, no in-Rust ML), `#![warn(missing_docs)]`, module declarations (added incrementally per task).
- [ ] `cargo build` (empty lib) to confirm the scaffold compiles.
- [ ] Commit: `chore: scaffold dora-openarm-classifier-rust crate`.

### Task 2: Numpy-compatible sliding median (TDD)

**Files:** Create `src/median.rs`, `tests/median.rs`.

- [ ] Write failing tests in `tests/median.rs`: odd-length median, even-length median (assert arithmetic mean of two middle sorted elements, e.g. `[1.0, 3.0]` → `2.0`, `[3.0,1.0,4.0,1.0]` sorted `[1,1,3,4]` → `(1.0+3.0)/2 = 2.0`), single-element, unsorted input, window shorter than configured size (3 of 5 slots filled).
- [ ] Implement `pub fn numpy_median(values: &[f64]) -> f64` in `src/median.rs`: clone into `Vec<f64>`, sort via `total_cmp`, odd → `sorted[n/2]`, even → `(sorted[n/2 - 1] + sorted[n/2]) / 2.0`. Document the numpy-compat contract in a doc comment (why average-of-two, not pick-one).
- [ ] Add `pub mod median;` to `lib.rs`.
- [ ] `cargo test median` green.
- [ ] Commit: `feat: add numpy-compatible sliding median`.

### Task 3: Position extraction (struct/flat qpos, the outer-length quirk)

**Files:** Create `src/position.rs`, `tests/position_extraction.rs`.

**Interfaces:** Consumes `arrow::array::ArrayRef`. Produces `PositionSample` (used by task 4's verdict computation) and `extract_position(&ArrayRef) -> Result<PositionSample, PositionError>`.

- [ ] Write failing tests: flat `Float32Array` len 16 → `len_for_gate() == 16`, `split_combined()` gives two `len_for_gate()==8` halves with correct values; flat len 8 → direct `gripper()` returns index 7; `StructArray` with `qpos: List<Float32>` field (build via `arrow::array::{StructArray, ListArray}` matching the real wire shape) → `len_for_gate() == 1` regardless of inner list length (test both an 8-long and 16-long inner list to prove independence), `gripper()` returns `None`; combined `position` split when the source is struct-wrapped → right keeps `len_for_gate()==1`, left becomes `len_for_gate()==0`; a malformed/unexpected Arrow type (e.g. `Int32Array`) → `Err(PositionError::UnsupportedType)`.
- [ ] Implement `PositionSample` as (roughly): `enum PositionSample { Flat(Vec<f32>), RowWrapped(usize) }` with `fn len_for_gate(&self) -> usize`, `fn gripper(&self) -> Option<f32>` (only `Flat` with `len>=8`), `fn split_combined(&self) -> (PositionSample, PositionSample)` (arithmetic `min(8,len)` / `saturating_sub(8)` for both variants — generalizes the observed always-1/always-0 case rather than hardcoding it).
- [ ] Implement `extract_position(array: &ArrayRef) -> Result<PositionSample, PositionError>`: if `array` downcasts to `StructArray`, get its `"qpos"` field; classify that field's `DataType` — `Float32` primitive → `Flat` (collect values); `List(Float32)`/`FixedSizeList(Float32,_)`/`LargeList(Float32)` → `RowWrapped(field.len())`; else `Err`. If `array` itself (no struct) is `Float32Array` → `Flat`; if it's a top-level List/FixedSizeList of Float32 → `RowWrapped(array.len())` (same quirk applies without a struct wrapper, per empirical verification in §1.6). Else `Err(PositionError::UnsupportedType)`.
- [ ] Add `pub mod position;` to `lib.rs`.
- [ ] `cargo test position` green.
- [ ] Commit: `feat: add position extraction with numpy outer-length quirk`.

### Task 4: Verdict / sticky latch state machine

**Files:** Create `src/verdict.rs`, `tests/verdict_latch.rs`.

**Interfaces:** Consumes `PositionSample` (task 3), `f64` aggregate score. Produces `Verdict` enum + `LatchState` used by both binaries.

- [ ] Write failing tests: no position data ever seen → vision-only fallback both above and below threshold; position data present but `len_for_gate < 8` on one side → vision-only fallback (not an error, not a panic); both sides `>=8`, grippers closed (`|g| <= gripper_threshold`, boundary exactly-equal must NOT count as open — strict `>`) → `FAIL` even if `agg >= threshold`, latch not set; both open + `agg >= threshold` (boundary exactly-equal DOES latch — non-strict `>=`) → latch sets, `SUCCESS`; latch stays `SUCCESS` on a later frame where `agg` drops back below threshold (sticky); latch previously set, then arm data becomes unavailable (simulate by feeding `None`/short position again) → verdict reverts to vision-only fallback comparison **independent of the latch** (this is the exact upstream quirk from §1.7 — assert it can print `FAIL` even though the latch internally remains `true`, and that a *subsequent* frame with valid arm data again reads `SUCCESS` because the latch was never cleared).
- [ ] Implement `pub struct LatchState { latched: bool }` with `pub fn compute(&mut self, agg: f64, threshold: f64, gripper_threshold: f64, right: Option<&PositionSample>, left: Option<&PositionSample>) -> VerdictOutcome` returning `{ verdict: Verdict, grip_info: Option<GripInfo> }` where `Verdict` is `Success`/`Fail` and `GripInfo{gr: f32, gl: f32, open: bool}` (for the console log line, task 7).
- [ ] Add `pub mod verdict;` to `lib.rs`.
- [ ] `cargo test verdict` green.
- [ ] Commit: `feat: add gripper-gated sticky success latch`.

### Task 5: Config parsing (CLI/env precedence, question requirement)

**Files:** Create `src/config.rs`, `tests/config_precedence.rs`.

**Interfaces:** Pure functions over explicit `args`/`env` maps (no process env mutation, for parallel-test-safe determinism). Produces `NodeConfig` and `ServerConfig` consumed by both `src/bin/*.rs`.

- [ ] Write failing tests for `NodeConfig::parse(args: &[String], env: &HashMap<String,String>)`: question from env only; question from CLI overriding env; question missing from both → `Err(ConfigError::MissingQuestion)`; window/threshold/gripper-threshold/classify-hz default values when absent; each overridden via env; each overridden via CLI (wins over env); invalid numeric string → parse error; `--mock` flag parsing (absent → false, present → true, no env fallback).
- [ ] Write failing tests for `ServerConfig::parse`: host/port/model-id defaults (`127.0.0.1`, `8000`, `None`); CLI overrides; **confirm no env fallback is read even if the matching env var is set** (asymmetry vs. node, per §1.2) — set `PORT`/`HOST`/`MODEL_ID` in the test's env map and assert the CLI defaults still win; `--mock` flag.
- [ ] Implement a minimal hand-rolled `--flag value` / `--flag=value` parser (no external crate — flags are fixed and few; keep it simple per repo convention of minimal deps) producing `NodeConfig`/`ServerConfig`, with exact default/precedence semantics from §1.1/§1.2.
- [ ] Add `pub mod config;` to `lib.rs`.
- [ ] `cargo test config` green.
- [ ] Commit: `feat: add CLI/env config parsing with upstream precedence`.

### Task 6: Rate limiter

**Files:** Create `src/ratelimit.rs`, `tests/ratelimit.rs`.

**Interfaces:** `Clock` trait for test injection; `RateLimiter` consumed by `src/bin/dora-openarm-classifier.rs`.

- [ ] Write failing tests: `classify_hz <= 0` → never drops; `classify_hz > 0`, frames arriving faster than `1/classify_hz` → dropped (limiter reports `false`/don't-proceed) without advancing the internal clock reference; a frame arriving after the interval → allowed, internal reference updates; a dropped frame does not reset the reference (matches `last_classify` only updating on non-dropped events).
- [ ] Implement `pub trait Clock { fn now(&self) -> std::time::Duration; }` (monotonic elapsed-since-start), `pub struct SystemClock` (real `Instant`-based), `pub struct RateLimiter<C: Clock> { min_interval: Duration, last: Option<Duration>, clock: C }` with `pub fn allow(&mut self) -> bool`.
- [ ] Add `pub mod ratelimit;` to `lib.rs`.
- [ ] `cargo test ratelimit` green.
- [ ] Commit: `feat: add classify-hz rate limiter`.

### Task 7: Arrow I/O helpers (image bytes, result output)

**Files:** Create `src/arrow_io.rs`, extend `tests/` inline unit tests (in-module, since these are thin Arrow-shape assertions).

**Interfaces:** Consumes `ArrayRef` (image input), `f64` aggregate + `Verdict` + `u32` frame (task 4/2). Produces `(Float32Array, HashMap metadata)` for `send_output`.

- [ ] Write failing unit tests (in `#[cfg(test)] mod tests` at bottom of `arrow_io.rs`): image bytes extraction from a `UInt8Array` round-trips exact bytes; result array is `Float32Array` len 1 containing `agg as f32`; metadata map has exactly two keys `verdict` (`"SUCCESS"`/`"FAIL"`) and `frame` (integer, 1-based).
- [ ] Implement `pub fn extract_image_bytes(array: &ArrayRef) -> Result<Vec<u8>, ArrowIoError>` (downcast `UInt8Array`, collect raw bytes — mirrors `to_numpy().tobytes()`, encoding-agnostic passthrough).
- [ ] Implement `pub fn build_result_output(agg: f64, verdict: Verdict, frame: u32) -> (Float32Array, ResultMetadata)` where `ResultMetadata` is a small struct the two `dora-node-api`/axum adapters can each translate into their own metadata representations (dora `MetadataParameters`, JSON body) — keep this struct dora-agnostic per the lib/bin split rule.
- [ ] Add `pub mod arrow_io;` to `lib.rs`.
- [ ] `cargo test arrow_io` green.
- [ ] Commit: `feat: add arrow image/result helpers`.

### Task 8: Scorer trait + RemoteScorer (golden multipart tests)

**Files:** Create `src/scorer/mod.rs`, `src/scorer/remote.rs`, `tests/remote_multipart.rs`.

**Interfaces:** `pub trait Scorer { fn score(&self, image_bytes: &[u8], question: &str) -> Result<ScoreResult, ScorerError>; }`, `pub struct ScoreResult { pub p_yes: f64, pub p_no: f64, pub score: f64 }`. Consumed by both binaries (task 11/12) via `Arc<dyn Scorer + Send + Sync>`.

- [ ] Write failing golden tests in `tests/remote_multipart.rs` using a minimal hand-rolled `std::net::TcpListener` request-capturing test server (parse one HTTP request manually — no new dev-dependency, keeps this self-contained and avoids picking an unproven multipart-test crate): assert the request line is `POST /classify HTTP/1.1`, `Content-Type: multipart/form-data; boundary=...`, body contains a `question` text part with the exact question string, a `threshold` text part with the exact float (matching Python's `str(float)` formatting closely enough to assert numeric equality after parsing back, not byte-for-byte string match — document why), and an `image` file part with `filename="image.jpeg"`, `Content-Type: image/jpeg`, and exact byte content. Also test: 200 response with `{"score": 0.7, "p_yes":0.8,"p_no":0.3}` → `Ok(ScoreResult{score:0.7,..})`; non-200 response → `Err` (the node's caller decides frame-drop policy, task 11 — document that unlike Python's silent `None`, the Rust `Scorer` trait surfaces an explicit `Err` and the *adapter* implements the drop-and-continue policy, keeping the library layer honest/testable); response body missing `score` key → `Err` (matches Python's `KeyError` crash — but as a recoverable `Result`, not a process abort, which is a deliberate, documented improvement over upstream's crash-on-malformed-response); health check helper `fn health_check(base_url, timeout) -> Result<(), ScorerError>` — any reachable response (even non-2xx) is `Ok`, only transport errors are `Err`.
- [ ] Implement `RemoteScorer { base_url: String, client: reqwest::blocking::Client }` using `reqwest::blocking::multipart::Form` with `.text("question", question)`, `.text("threshold", threshold.to_string())`, `.part("image", Part::bytes(image_bytes).file_name("image.jpeg").mime_str("image/jpeg")?)`, `POST {base_url}/classify` with a 10s timeout; `health_check` does `GET {base_url}/health` with a 5s timeout.
- [ ] Add `pub mod scorer;` (with `pub mod remote;`) to `lib.rs`.
- [ ] `cargo test remote_multipart` green.
- [ ] Commit: `feat: add remote HTTP scorer client with golden multipart tests`.

### Task 9: Bundled Python sidecar (real, functional, torch-free plumbing tests)

**Files:** Create `sidecar/topreward.py` (vendored), `sidecar/main.py`, `sidecar/requirements.txt`, `sidecar/README.md`, `src/scorer/sidecar.rs`, `tests/sidecar_protocol.rs`, `tests/fixtures/fake_sidecar.py`.

- [ ] Copy `upstream/dora-openarm-classifier/src/dora_openarm_classifier/topreward.py` verbatim into `sidecar/topreward.py`, keep the Apache-2.0 header, add one provenance line above the module docstring: `# Vendored verbatim from enactic/dora-openarm-classifier (src/dora_openarm_classifier/topreward.py).`
- [ ] Write `sidecar/main.py`: parses `--model-id` (optional); on startup constructs `TOPRewardScorer(model_id)` (imports from the vendored `topreward.py`); prints `SIDECAR_READY` to stdout and flushes, once ready; then loops reading one JSON line at a time from stdin (`{"question": str, "image_b64": str}`), base64-decodes the image, `PIL.Image.open(io.BytesIO(...)).convert("RGB")`, calls `scorer.score(image, question)`, writes one JSON line to stdout (`{"p_yes":..,"p_no":..,"score":..}`) or, on any exception, `{"error": str(e)}`, and continues (does not crash the whole process on one bad frame — a deliberate, documented improvement over the upstream node's `KeyError`-crashes-everything behavior for the analogous remote path). Exits cleanly on stdin EOF.
- [ ] Write `sidecar/requirements.txt` documenting the exact original deps from `pyproject.toml`: `torch==2.8.*`, `torchvision==0.23.*`, `transformers`, `accelerate`, `qwen-vl-utils`, `pillow`.
- [ ] Write `sidecar/README.md`: explains the boundary (why Qwen3-VL can't be pure Rust, per MIGRATION_MATRIX row 22), exact protocol (JSON-lines request/response shapes above), how `SidecarScorer` spawns it, and that GPU/model-download has **not** been exercised in CI or this session — first real run will download `Qwen/Qwen3-VL-4B-Instruct` from HF Hub under Qwen's license.
- [ ] Write `tests/fixtures/fake_sidecar.py`: a torch-free, stdlib-only Python script implementing the *same* JSON-lines protocol as `sidecar/main.py` but returning a deterministic score derived from input length (e.g. `score = min(1.0, len(image_b64) / 1000)`) — used only to test the Rust IPC framing, clearly commented as test-only and not the real scorer.
- [ ] Write failing tests in `tests/sidecar_protocol.rs`: spawn `python3 tests/fixtures/fake_sidecar.py` (skip test gracefully with a printed reason if `python3` is not on `PATH`, to keep CI portable — but assert the spawn logic itself, not skip silently without a message), wait for the `SIDECAR_READY` handshake line, send a request, assert the parsed `ScoreResult` matches the fake script's deterministic formula; assert a second request on the same process (model loaded once, reused per request — matches upstream's `TOPRewardScorer()` constructed once at startup); assert a malformed image_b64 triggers the fake script's error path and `SidecarScorer::score` returns `Err`, and that the process is still usable for a subsequent good request (no crash-the-whole-sidecar-on-one-bad-frame).
- [ ] Implement `SidecarScorer` in `src/scorer/sidecar.rs`: `pub fn spawn(python: &Path_or_str, script: &Path, model_id: Option<&str>) -> Result<Self, ScorerError>` spawns the process with piped stdin/stdout, reads the `SIDECAR_READY` line (with a startup timeout), implements `Scorer` by writing one JSON line + reading one JSON line per call (base64-encoding image bytes via a small local base64 encoder — check task 1's deps for whether to add a `base64` crate; if none is pulled in yet, add `base64 = "0.22"` to `Cargo.toml`, it's the standard minimal choice project-wide).
- [ ] Add `pub mod sidecar;` under `scorer` in `lib.rs`.
- [ ] `cargo test sidecar_protocol` green (or explicitly skipped with a clear stderr message if `python3` truly absent — note in the final report whether it ran).
- [ ] Commit: `feat: add bundled Python sidecar scorer with torch-free protocol tests`.

### Task 10: MockScorer (explicit opt-in only)

**Files:** Create `src/scorer/mock.rs`, inline unit tests.

- [ ] Write failing unit test: `MockScorer` never used unless explicitly constructed (no `Default` that silently activates it inside `NodeConfig`/`ServerConfig` resolution — assert `--mock` flag is required by checking `config.rs`'s test suite already covers this, task 5); deterministic score derivation documented (e.g. hash of `image_bytes` + `question` folded into `[0,1]`) so tests are reproducible; doc comment explicitly states "test-only / dry-run, never used unless `--mock` is passed."
- [ ] Implement `MockScorer` implementing `Scorer`.
- [ ] Add `pub mod mock;` under `scorer` in `lib.rs`.
- [ ] Commit: `feat: add explicit-opt-in mock scorer for dry-run/testing`.

### Task 11: HTTP server app (axum) + contract tests

**Files:** Create `src/http_server.rs`, `tests/server_contract.rs`.

**Interfaces:** Consumes `Arc<dyn Scorer + Send + Sync>` (task 8/9/10). Produces `axum::Router` consumed by `src/bin/dora-openarm-classifier-server.rs`.

- [ ] Write failing tests in `tests/server_contract.rs`: spawn the router bound to `127.0.0.1:0` (OS-assigned port) inside a `#[tokio::test]` with a `MockScorer` backend; `GET /health` → `200 {"status":"healthy"}`; `POST /classify` multipart with `question`+`image` → `200` with `{p_yes,p_no,score}` all present and numeric; `POST /classify` with an **extra undeclared `threshold` field** → still `200` (not `422`) — this is the exact contract requirement from §1.10; missing `question` → `422`; missing `image` → `422`; scorer returning `Err` → `500`.
- [ ] Implement `pub fn build_router(scorer: Arc<dyn Scorer + Send + Sync>) -> axum::Router` with `GET /health` and `POST /classify` (axum's built-in `Multipart` extractor, iterating parts and matching by field name so extra fields are naturally ignored — no explicit allow-list rejection logic needed, which is what makes accept-and-ignore free).
- [ ] Add `pub mod http_server;` to `lib.rs`.
- [ ] `cargo test server_contract` green.
- [ ] Commit: `feat: add axum server contract with accept-and-ignore threshold field`.

### Task 12: `dora-openarm-classifier` binary (node adapter)

**Files:** Create `src/bin/dora-openarm-classifier.rs`.

- [ ] Implement: parse `NodeConfig` from `std::env::args()`/`std::env::vars()` (task 5); build a `Scorer`: `--mock` → `MockScorer`; else `--server-url` set → `RemoteScorer` + startup `health_check` (print + propagate error exactly per §1.3/§1.9 semantics, process exits non-zero on failure); else → spawn `SidecarScorer` in-process (bundled `sidecar/main.py`, default model id) as the local-mode boundary, printing the same `Loading Qwen3-VL ...` / ready sequence upstream prints, honestly documented as sidecar-backed. Print the `Ready:` / `window:` / `threshold:` / `question:` lines matching §1.3's exact format. Run `dora_node_api::DoraNode::init_from_env()`, loop `events.recv()`/`for event in node` equivalent, `Event::Input{id,data,..}` dispatch: `position`/`position_right`/`position_left` → `position::extract_position` + store in `Option<PositionSample>` locals, `image` → rate limiter (task 6) → `arrow_io::extract_image_bytes` → `scorer.score(...)` (Err → log + continue, matching §1.9's frame-drop-on-non-200 policy) → push to `VecDeque<f64>` capped at `window` (task 2's `numpy_median`) → `verdict::LatchState::compute` (task 4) → increment frame counter → console log line (mirror the `frame {n:03}  P_yes=...  window_median=...  grip(...)  -> VERDICT` format) → `arrow_io::build_result_output` → `node.send_output("result", ...)`.
- [ ] Manual smoke test: `cargo run --bin dora-openarm-classifier -- --question test --mock` outside a dora runtime will fail at `DoraNode::init_from_env()` (expected, no dora daemon present) — verify it fails at *that* point (proving config/scorer construction succeeded first) rather than earlier, by checking the printed `Ready:` banner appears before the dora-init error.
- [ ] Commit: `feat: implement dora-openarm-classifier node binary`.

### Task 13: `dora-openarm-classifier-server` binary

**Files:** Create `src/bin/dora-openarm-classifier-server.rs`.

- [ ] Implement: parse `ServerConfig` (task 5); build scorer: `--mock` → `MockScorer`; else spawn `SidecarScorer` with `--model-id` passthrough (bundled `sidecar/main.py`), matching `Loading model...` / `Ready!` print sequence from §1.2/upstream `server.py:89,95`; build `http_server::build_router` (task 11); `#[tokio::main]` bind `TcpListener` at `host:port`, `axum::serve(...).await`.
- [ ] Manual smoke test: `cargo run --bin dora-openarm-classifier-server -- --mock --port 0` — bind to an ephemeral port (log the resolved port), `curl 127.0.0.1:<port>/health` in a second shell, confirm `{"status":"healthy"}`.
- [ ] Commit: `feat: implement dora-openarm-classifier-server binary`.

### Task 14: README, final compatibility-notes pass, quality gates, commit

**Files:** `README.md` (full rewrite from stub), review all source files for Apache header + `missing_docs` compliance.

- [ ] Write `README.md` following the sibling structure: `# dora-openarm-classifier-rust` → `## Behavior` (inputs/outputs tables, mirroring upstream's) → `## Architecture` (lib/bin split, scorer trait + three backends) → `## The Python sidecar boundary` (explicit: why, exact protocol, deps, how to install them, that GPU/model runtime is untested here) → `## Usage` (both binaries, `--server-url` vs local vs `--mock`, example dataflow YAML) → `## Compatibility notes` (document every deliberate deviation found in this plan: struct-wrapped-position outer-length quirk preserved as-is; `Result`-based error surfacing instead of Python's crash-on-missing-`score`-key or `None`-swallowing, with the adapter still implementing equivalent drop-and-continue policy; `--mock` addition; no env fallback on server flags, confirmed intentional asymmetry) → `## Development` → `## License` → `## Code of Conduct`.
- [ ] Run `cargo fmt --check`; fix via `cargo fmt` if needed, re-check.
- [ ] Run `cargo clippy --all-targets --all-features -- -D warnings`; fix all findings (no `#[allow]` suppression unless a finding is a genuine false positive, documented inline why).
- [ ] Run `cargo test --all-targets --all-features`; confirm every test from tasks 2–11 passes; note in the final report which sidecar tests actually executed (`python3` present or not) and confirm no test silently required GPU/torch.
- [ ] Run `cargo build --release --all-features`; confirm both binaries appear in `target/release/`.
- [ ] `git add -A && git commit` with a conventional message once all four gates are green, in this same session (per explicit task instruction — do not stop for a separate approval round).

---

## 4. Self-review notes

- **Spec coverage:** CLI/env precedence (task 5), question requirement (task 5), remote `/health`+multipart `/classify` timeout/status semantics (tasks 8, 11), Float32 result output (task 7), verdict/frame metadata (tasks 4, 7), rate limiting (task 6), numpy-compatible median incl. even windows (task 2), right/left/combined struct-or-flat qpos extraction (task 3), gripper-open gating + sticky latch (task 4), image bytes handling (task 7) — all covered. `--server-url` mode is fully real (task 8, reqwest against a real socket in tests, no mocked transport in the shipped code path). Server binary is real axum + real sidecar-or-mock backend, never silently fake (tasks 9, 11, 13). `--mock` is explicit and test-only everywhere (task 10, enforced by task 5's config tests).
- **No placeholders:** every task above specifies exact function signatures, exact test assertions, and exact upstream line-level behavior to match — no "add appropriate error handling" language.
- **Type consistency:** `Scorer`/`ScoreResult` (task 8) is the one interface both `RemoteScorer` (8), `SidecarScorer` (9), and `MockScorer` (10) implement and that both binaries (12/13) and the server router (11) consume as `Arc<dyn Scorer + Send + Sync>` — checked consistent across all tasks. `PositionSample` (task 3) is the one type task 4 and task 12 consume.
