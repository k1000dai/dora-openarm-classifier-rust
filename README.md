# dora-openarm-classifier-rust

Behavior-compatible Rust port of
[dora-openarm-classifier](https://github.com/enactic/dora-openarm-classifier):
a dora-rs node that classifies whether the current state completes a task
successfully, using a sliding-window vision score gated by gripper state.

## Behavior

For each incoming camera frame, the node scores "is the task complete?"
against a yes/no question, keeps a sliding window of the last `--window`
scores, and reports the window median as the verdict. When arm positions
are provided, `SUCCESS` is only latched once the grippers are open
(release) **and** the vision window agrees -- combining vision and
proprioception, exactly like upstream.

### Inputs

| Input | Description |
| --- | --- |
| `image` | JPEG bytes (uint8 array). Triggers a classification. |
| `position` | Optional 16-dim arm state `[right(8), left(8)]`; gripper joints at indices 7 and 15. |
| `position_right` | Optional 8-dim right arm state; gripper joint at index 7. |
| `position_left` | Optional 8-dim left arm state; gripper joint at index 7. |

Positions may be plain arrays or `StructArray`s with a `qpos` field. They
are stored and applied to the next incoming `image`. Without any position
input, the node falls back to a vision-only verdict.

### Outputs

| Output | Description |
| --- | --- |
| `result` | Float32 window-median score. Metadata carries `verdict` (`SUCCESS`/`FAIL`) and `frame` (1-based frame counter). |

## Architecture

Lib/bin split, strictly: `src/*.rs` is a pure, dora-agnostic library
(sliding median, position extraction, gripper-gated sticky latch, rate
limiting, config parsing, Arrow I/O helpers, and a `Scorer` trait). The two
binaries under `src/bin/` are thin dora/HTTP adapters that only pump
events and delegate everything else to the library, so nearly all logic is
unit-testable without a running dora daemon.

`Scorer` has three implementations:

- **`RemoteScorer`** (`src/scorer/remote.rs`) -- a real `reqwest` blocking
  multipart HTTP client, used by the node's `--server-url` mode. This is
  fully real: no mock, no stub. Golden tests in `tests/remote_multipart.rs`
  assert the exact multipart field shape upstream sends.
- **`SidecarScorer`** (`src/scorer/sidecar.rs`) -- spawns the bundled
  Python sidecar (see below) and speaks a small JSON-lines protocol over
  its stdin/stdout. Used by the node's local mode and by the server
  binary's default backend.
- **`MockScorer`** (`src/scorer/mock.rs`) -- deterministic, **only ever
  selected by an explicit `--mock` flag**, for tests and dry-runs. Neither
  binary uses it by default.

## The Python sidecar boundary

Qwen3-VL (the vision-language model upstream's `TOPRewardScorer` scores
frames with) has no Rust, candle, or ONNX implementation. Reimplementing it
would mean bit-for-bit reproducing `transformers`' chat template and
`qwen_vl_utils`' image preprocessing -- any divergence changes the score.
Per this project's `MIGRATION_MATRIX.md` (row 22), a full port is rated
XL and not recommended.

Rather than silently substituting a fake score, both binaries delegate
real scoring to `sidecar/`: a Python subprocess that vendors upstream's
`topreward.py` verbatim behind a JSON-lines stdin/stdout protocol. See
`sidecar/README.md` for the exact protocol, dependency list, and
installation instructions.

**Neither this session nor this repository's CI has GPU access or the
`torch`/`transformers` stack installed.** The sidecar's IPC framing (spawn,
ready handshake, request/response round-trip, error-does-not-crash
behavior) is tested in `tests/sidecar_protocol.rs` against a torch-free
fake script. The real model load, inference, and first-run weight download
from the Hugging Face Hub have not been run end-to-end anywhere in this
project -- do not assume they work until you've run them yourself.

## Usage

Build both binaries:

```bash
cargo build --release
```

### Against a running server (`--server-url`, fully real)

```bash
# Terminal 1: start the server (spawns the bundled sidecar by default)
dora-openarm-classifier-server --port 8000

# Terminal 2 (or via the dataflow): run the node against it
dora-openarm-classifier --question "Is the object placed in the box?" \
  --server-url http://127.0.0.1:8000
```

### Local mode (no `--server-url`)

The node spawns the bundled sidecar itself, in-process, matching
upstream's "load the model locally" default -- see the sidecar boundary
section above for what that actually means at runtime.

```bash
dora-openarm-classifier --question "Is the object placed in the box?"
```

### Dry-run / testing (`--mock`, explicit only)

```bash
dora-openarm-classifier --question "test" --mock
dora-openarm-classifier-server --mock --port 8000
```

### Dataflow YAML

```yaml
nodes:
  - id: classifier
    build: true
    path: dora-openarm-classifier
    env:
      QUESTION: "Is the object placed in the box?"
    inputs:
      image: camera/image
      position_right: arm-right/state
      position_left: arm-left/state
    outputs:
      - result
```

### Command line options

Each node option can also be set through the matching environment
variable, with **CLI flag > env var > default** precedence.

| Option | Environment variable | Default | Description |
| --- | --- | --- | --- |
| `--question` | `QUESTION` | (required) | Yes/no success question asked about each image. |
| `--server-url` | `SERVER_URL` | (unset; local sidecar) | URL of `dora-openarm-classifier-server`. |
| `--window` | `WINDOW` | `5` | Sliding-window size in frames. |
| `--threshold` | `THRESHOLD` | `0.5` | `P_yes` threshold for `SUCCESS`. |
| `--gripper-threshold` | `GRIPPER_THRESHOLD` | `0.2` | `\|gripper joint\|` above which a gripper counts as open. |
| `--classify-hz` | `CLASSIFY_HZ` | `0.0` | Max inference rate; frames arriving faster are dropped (`0` = no limit). |
| `--mock` | none (Rust-port addition) | `false` | Force the deterministic mock scorer. Test/dry-run only. |

The server (`dora-openarm-classifier-server`) accepts `--host` (default
`127.0.0.1`), `--port` (default `8000`), `--model-id` (default
`Qwen/Qwen3-VL-4B-Instruct`), and `--mock`. **Confirmed asymmetry with the
node, preserved from upstream: the server has no environment-variable
fallback for any of these flags.**

## Compatibility notes

Deliberate points where this port's behavior was verified against
upstream, or where it deviates and why:

- **Struct-wrapped position outer-length quirk (preserved, not fixed).**
  Empirically verified against real pyarrow: when a position input arrives
  as a `StructArray`'s `qpos: List<Float32>` field (or as a top-level
  `List`/`FixedSizeList`), `to_numpy(zero_copy_only=False)`'s length is the
  array's *row* count (always 1 for these single-row inputs), not its
  float count. The downstream `len(...) >= 8` gripper-gate check can only
  ever pass for flat primitive-array positions; struct-wrapped positions
  (the real-hardware wire format) always fall back to the vision-only
  verdict branch. See `src/position.rs` for the full analysis.
- **Sticky latch / vision-fallback interaction (preserved, not fixed).**
  The success latch is only ever *set* in the arm-aware branch and is
  never cleared, but the vision-only fallback branch computes its verdict
  independently of the latch. A session that already latched `SUCCESS` can
  still report `FAIL` on a frame that loses arm data, then `SUCCESS` again
  once arm data returns -- see `src/verdict.rs`.
- **Numpy-compatible median.** Even-length windows average the two middle
  elements after sorting, matching `np.median` exactly, not "pick the
  lower/upper middle."
- **Errors are `Result`s, not silent drops or crashes.** Upstream returns
  `None` on a non-200 remote response (silently dropping the frame) and
  lets a missing `"score"` JSON key `KeyError`-crash the whole process.
  This port's `Scorer` trait surfaces every failure as an `Err`; the node
  adapter (`src/bin/dora-openarm-classifier.rs`) implements the equivalent
  drop-and-continue policy explicitly at the call site, so the policy is
  visible and testable rather than implicit in exception propagation.
- **`--mock` is a Rust-port addition**, with no upstream equivalent and
  deliberately no environment-variable fallback. It is never selected
  unless passed explicitly.
- **Arrow/`dora-node-api` version pin.** `arrow`/`arrow-ipc` are pinned to
  the exact `54.2.1` that `dora-node-api = "0.5.0"` (`default-features =
  false`) depends on, so `ArrayRef` values cross the library/adapter
  boundary as the same type -- matching the two existing sibling ports'
  convention.
- **Sidecar script resolution.** Both binaries locate the bundled sidecar
  at `sidecar/main.py` relative to this crate's source tree by default
  (via `CARGO_MANIFEST_DIR`, embedded at compile time), with
  `DORA_OPENARM_CLASSIFIER_SIDECAR_PYTHON` /
  `DORA_OPENARM_CLASSIFIER_SIDECAR_SCRIPT` environment variables to
  override the interpreter and script path. This works for `cargo
  run`/`cargo test` from a checkout; a relocated/installed binary must set
  the override explicitly. This is a Rust-port-only concern with no
  upstream CLI/env surface to preserve, so it does not touch the
  question/window/threshold/etc. flags above.

## Development

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-targets --all-features
cargo build --release --all-features
```

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by the upstream
project's Code of Conduct.
