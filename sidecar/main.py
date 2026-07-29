# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""JSON-lines sidecar driver for the vendored TOPReward scorer.

Spawned by the Rust `SidecarScorer` (src/scorer/sidecar.rs) as a
subprocess. Loads the model once, then serves one request per input line
on stdin, replying with one JSON line on stdout per request:

  stdin  (per request): {"question": "...", "image_b64": "..."}
  stdout (per request): {"p_yes": 0.8, "p_no": 0.1, "score": 0.89}
                     or: {"error": "..."}   (does not crash the process)

On startup, once the model is loaded, prints the literal line
`SIDECAR_READY` to stdout and flushes -- the Rust side waits for this
handshake before sending any requests. Exits cleanly on stdin EOF.

See README.md in this directory for the full protocol and dependency list.
"""

import argparse
import base64
import io
import json
import sys

from PIL import Image

from topreward import TOPRewardScorer


def main():
    """Load the model once, then serve JSON-lines requests from stdin."""
    parser = argparse.ArgumentParser(description="TOPReward sidecar")
    parser.add_argument("--model-id", type=str, default=None)
    args = parser.parse_args()

    print("Loading model...", flush=True)
    scorer = TOPRewardScorer(args.model_id) if args.model_id else TOPRewardScorer()
    print("SIDECAR_READY", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            image_bytes = base64.b64decode(request["image_b64"])
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            p_yes, p_no, score = scorer.score(image, request["question"])
            response = {"p_yes": float(p_yes), "p_no": float(p_no), "score": float(score)}
        except Exception as error:  # noqa: BLE001 - never crash the sidecar on one bad frame
            response = {"error": str(error)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
