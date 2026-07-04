"""
Sends requests to the running API to simulate live traffic. For the first
part of the run, it replays real held-out data (no drift). After
--drift-after requests, it starts scaling up 'mean radius' by 40% for every
request, simulating a real-world scenario like a sensor recalibration or an
upstream pipeline bug.

Run AFTER starting the API. Usage:
  python scripts/generate_traffic.py --requests 300 --drift-after 150
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from modelwatch.config import get_settings  # noqa: E402


def main() -> None:
    settings = get_settings()

    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--drift-after", type=int, default=150,
                         help="request number after which to start injecting drift")
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--api-url", default=f"http://127.0.0.1:{settings.api_port}/predict")
    args = parser.parse_args()

    test_data = np.load(Path(settings.artifacts_dir) / "test_data.npy")
    with open(settings.feature_names_path) as f:
        feature_names = json.load(f)
    radius_idx = feature_names.index("mean radius")

    rng = np.random.default_rng(0)

    for i in range(args.requests):
        row = test_data[rng.integers(0, len(test_data))].copy()

        drifting = i >= args.drift_after
        if drifting:
            row[radius_idx] *= 1.4

        try:
            resp = requests.post(args.api_url, json={"features": row.tolist()}, timeout=5)
            resp.raise_for_status()
            result = resp.json()
            tag = "DRIFTED" if drifting else "normal "
            print(f"[{i+1}/{args.requests}] {tag}  "
                  f"prediction={result['prediction']} "
                  f"prob={result['probability']:.2f} "
                  f"latency={result['latency_ms']:.1f}ms")
        except requests.exceptions.RequestException as e:
            print(f"Request {i+1} failed: {e}. Is the API running at {args.api_url}?")
            return

        time.sleep(args.delay)

    print("\nDone. Now run: python -m modelwatch.jobs.drift_check")


if __name__ == "__main__":
    main()
