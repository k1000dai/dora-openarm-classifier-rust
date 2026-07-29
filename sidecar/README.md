# The Python sidecar boundary

Qwen3-VL (the vision-language model upstream's `TOPRewardScorer` scores
frames with) has no Rust, [candle](https://github.com/huggingface/candle),
or ONNX implementation. Reproducing it in Rust would mean reimplementing
`transformers`' exact chat template, `qwen_vl_utils`' "smart resize"
image preprocessing, and the model's own attention/generation code
bit-for-bit -- any divergence changes the logits the score is read from.
`MIGRATION_MATRIX.md` (row 22, in the parent `dora-openarm-rust-ports`
checkout) rates a full port XL and not recommended.

Rather than silently substituting a fake score, both Rust binaries
(`dora-openarm-classifier` in local mode, and
`dora-openarm-classifier-server` by default) delegate real scoring to this
directory: a Python subprocess that loads the model once and answers
requests over a small stdin/stdout JSON-lines protocol.

## Files

- `topreward.py` -- vendored **verbatim** from upstream
  (`src/dora_openarm_classifier/topreward.py`), unmodified apart from an
  added provenance comment. This is the actual scorer: model loading,
  chat-template application, next-token softmax, and the
  `P_yes / (P_yes + P_no)` normalization.
- `main.py` -- the sidecar driver. Not upstream code; this port's own thin
  JSON-lines wrapper around `topreward.py`.
- `requirements.txt` -- the exact dependency surface, copied from
  upstream's `pyproject.toml`.

## Protocol

1. Rust spawns `python3 main.py [--model-id MODEL_ID]` with piped
   stdin/stdout.
2. The sidecar loads the model once (this downloads
   `Qwen/Qwen3-VL-4B-Instruct`, or the given `--model-id`, from the
   Hugging Face Hub under Qwen's own license, on first run) and prints the
   literal line `SIDECAR_READY` to stdout, flushed.
3. For each frame, Rust writes one line of JSON to stdin:
   `{"question": "...", "image_b64": "<base64-encoded image bytes>"}`.
4. The sidecar replies with one line of JSON to stdout: either
   `{"p_yes": <f64>, "p_no": <f64>, "score": <f64>}` on success, or
   `{"error": "<message>"}` on failure -- a bad frame does **not** crash
   the sidecar; it keeps serving the next request.
5. Closing stdin (EOF) exits the sidecar cleanly.

## Installing dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r sidecar/requirements.txt
```

Point `SidecarScorer` at whichever `python3` has these installed (see
`--python` in the Rust binaries' `--help`, if exposed, or the
`SidecarScorer::spawn` constructor).

## Untested runtime, stated plainly

Neither this session nor this repository's CI has GPU access or the
`torch`/`transformers` stack installed. The IPC framing (spawn, the
`SIDECAR_READY` handshake, request/response JSON round-trips, and the
error-does-not-crash-the-process behavior) is exercised in
`tests/sidecar_protocol.rs` against a torch-free fake script
(`tests/fixtures/fake_sidecar.py`) that speaks the same protocol. The real
model load, inference, and first-run weight download from the Hugging
Face Hub have **not** been run end-to-end anywhere in this project.
