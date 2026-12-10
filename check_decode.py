"""Require identical greedy-step logits from cached and full-context generation."""

import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
failed = []
for layer, details in report.items():
    for name in ("prompt_1", "prompt_4"):
        result = details[name]
        print(layer, name, result, flush=True)
        if not result["logits_match"]:
            failed.append(f"{layer}/{name}")
if failed:
    sys.exit("Cached decoding disagreed with full-context recomputation for " + ", ".join(failed))
