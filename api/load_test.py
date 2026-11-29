"""Latency and concurrency of the running API: the same request, one at a time and in parallel.

For each endpoint it sends ``--requests`` copies of the warm-up request (``api/warmup.py``) at
each concurrency level and reports, per level: successful calls, median and p95 latency,
throughput (calls per minute) and, where the response says it, tokens per second.
One untimed call per endpoint goes first, so model loading is not counted.

    uv run python -m api.load_test --url http://localhost:8093
    uv run python -m api.load_test --endpoints /reasoning --concurrency 1 --requests 5
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from api.warmup import CALLS

BODIES = {path: body for method, path, body in CALLS if method == "POST"}
TOKEN_FIELDS = {"/reasoning": "tokens_generated", "/agent": "tokens_used"}


def call(url: str, path: str) -> dict:
    """One timed POST; never raises, so one failure does not stop the run."""
    start = time.perf_counter()
    try:
        reply = httpx.post(url + path, json=BODIES[path], timeout=900)
        status = reply.status_code
        data = reply.json() if status == 200 else {}
    except httpx.HTTPError as exc:
        status, data = f"error: {exc.__class__.__name__}", {}
    seconds = time.perf_counter() - start
    return {"status": status, "seconds": seconds, "tokens": data.get(TOKEN_FIELDS.get(path, ""))}


def run_level(url: str, path: str, n: int, concurrency: int) -> dict:
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda _: call(url, path), range(n)))
    wall = time.perf_counter() - start
    ok = [r for r in results if r["status"] == 200]
    latencies = sorted(r["seconds"] for r in ok)
    row = {
        "endpoint": path,
        "concurrency": concurrency,
        "requests": n,
        "ok": len(ok),
        "errors": sorted({str(r["status"]) for r in results if r["status"] != 200}),
        "wall_seconds": round(wall, 1),
        "calls_per_minute": round(len(ok) / wall * 60, 1),
    }
    if latencies:
        row["median_seconds"] = round(statistics.median(latencies), 1)
        row["p95_seconds"] = round(latencies[max(0, round(0.95 * len(latencies)) - 1)], 1)
        tokens = [r["tokens"] for r in ok if r["tokens"]]
        if tokens:
            row["mean_tokens"] = round(statistics.mean(tokens))
            row["tokens_per_second"] = round(sum(tokens) / sum(r["seconds"] for r in ok), 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://localhost:8077")
    parser.add_argument("--endpoints", nargs="+", default=list(BODIES))
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--requests", type=int, default=8, help="calls per level")
    parser.add_argument("--out", default="reports/api_load.json")
    args = parser.parse_args()

    rows = []
    for path in args.endpoints:
        first = call(args.url, path)
        print(f"{path}: warm-up {first['status']} in {first['seconds']:.1f} s", flush=True)
        for level in args.concurrency:
            row = run_level(args.url, path, args.requests, level)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    print("\n| Endpoint | A la vez | OK | Mediana (s) | p95 (s) | Llamadas/min | Tokens/s |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['endpoint']} | {r['concurrency']} | {r['ok']}/{r['requests']} "
            f"| {r.get('median_seconds', '—')} | {r.get('p95_seconds', '—')} "
            f"| {r['calls_per_minute']} | {r.get('tokens_per_second', '—')} |"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"url": args.url, "rows": rows}, indent=1, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
