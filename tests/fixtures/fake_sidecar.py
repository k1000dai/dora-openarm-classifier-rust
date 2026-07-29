#!/usr/bin/env python3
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

"""Test-only, torch-free stand-in for sidecar/main.py.

Speaks the exact same JSON-lines protocol (SIDECAR_READY handshake,
{question,image_b64} request, {p_yes,p_no,score}/{error} response) but
returns a deterministic score derived from the base64 payload length
instead of running any real model. Used ONLY by tests/sidecar_protocol.rs
to exercise the Rust IPC framing without requiring torch/transformers/a
GPU. This is NOT the real scorer -- see sidecar/main.py and
sidecar/README.md for that.
"""

import base64
import json
import sys


def main():
    """Serve deterministic, torch-free JSON-lines responses for testing."""
    print("SIDECAR_READY", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            if request.get("question") == "__trigger_error__":
                raise ValueError("triggered test error")
            image_bytes = base64.b64decode(request["image_b64"], validate=True)
            score = min(1.0, len(image_bytes) / 1000.0)
            response = {"p_yes": score, "p_no": 1.0 - score, "score": score}
        except Exception as error:  # noqa: BLE001 - mirror main.py's never-crash policy
            response = {"error": str(error)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
