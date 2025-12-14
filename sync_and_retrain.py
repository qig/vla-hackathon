#!/usr/bin/env python3
"""
Sync crowd-collected CSVs from GCS to ./data and trigger retraining.

This is intentionally simple and uses `gsutil` (part of the gcloud SDK) so you
don't need extra Python deps locally.

Example:
  python3 sync_and_retrain.py \\
    --gcs-uri gs://YOUR_BUCKET/trajectories/public \\
    --local-dir data \\
    --min-new-files 5 \\
    --retrain-url http://localhost:8000/retrain \\
    --task-prefix Reach
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)


def gsutil_available() -> bool:
    try:
        run(["gsutil", "version"])
        return True
    except Exception:
        return False


def list_remote(gcs_uri: str) -> list[str]:
    # Returns full gs:// URIs
    out = run(["gsutil", "ls", f"{gcs_uri.rstrip('/')}/**.csv"])
    return [line.strip() for line in out.splitlines() if line.strip().startswith("gs://")]


def load_state(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text())
        return set(data.get("seen", []))
    except Exception:
        return set()


def save_state(path: Path, seen: set[str]) -> None:
    path.write_text(json.dumps({"seen": sorted(seen)}, indent=2))


def download_new(remote_files: list[str], seen: set[str], local_dir: Path) -> int:
    local_dir.mkdir(parents=True, exist_ok=True)
    new_files = [uri for uri in remote_files if uri not in seen]
    for uri in new_files:
        # Preserve filename only; if you want folder structure, change this.
        filename = uri.rsplit("/", 1)[-1]
        target = local_dir / filename
        # Avoid overwriting if a file with the same name exists locally.
        if target.exists():
            stem, suffix = target.stem, target.suffix
            i = 1
            while True:
                candidate = local_dir / f"{stem}_{i}{suffix}"
                if not candidate.exists():
                    target = candidate
                    break
                i += 1
        run(["gsutil", "cp", uri, str(target)])
        seen.add(uri)
    return len(new_files)


def trigger_retrain(retrain_url: str, task_prefix: str, epochs: int) -> None:
    import urllib.request

    payload = json.dumps({"epochs": epochs, "task_prefix": task_prefix}).encode("utf-8")
    req = urllib.request.Request(
        retrain_url,
        method="POST",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status not in (200, 202):
            raise RuntimeError(f"retrain failed: {resp.status} {body}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gcs-uri", required=True, help="e.g. gs://bucket/trajectories/public")
    ap.add_argument("--local-dir", default="data")
    ap.add_argument("--state-file", default=".sync_state.json")
    ap.add_argument("--poll-seconds", type=int, default=30)
    ap.add_argument("--min-new-files", type=int, default=5)
    ap.add_argument("--retrain-url", default="http://localhost:8000/retrain")
    ap.add_argument("--task-prefix", default="Reach")
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    if not gsutil_available():
        print("Error: gsutil not found. Install Google Cloud SDK (gcloud) and run `gcloud auth login`.", file=sys.stderr)
        return 2

    local_dir = Path(args.local_dir)
    state_file = Path(args.state_file)
    seen = load_state(state_file)

    print(f"Watching {args.gcs_uri} -> {local_dir} (min_new_files={args.min_new_files})")
    while True:
        try:
            remote = list_remote(args.gcs_uri)
            new_count = download_new(remote, seen, local_dir)
            if new_count:
                save_state(state_file, seen)
                print(f"Downloaded {new_count} new files. Total seen={len(seen)}")
            if new_count >= args.min_new_files:
                print("Triggering retrain...")
                trigger_retrain(args.retrain_url, args.task_prefix, args.epochs)
                print("Retrain triggered.")
        except KeyboardInterrupt:
            print("Stopping.")
            break
        except Exception as e:
            print(f"Sync loop error: {e}", file=sys.stderr)

        time.sleep(args.poll_seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

