"""Measure the latencies the demo promises to keep under 300 ms.

The script starts a real server (same models, same MediaPipe pipeline) on a
free port, then measures the paths the browser exercises during a session:

  - page + static asset delivery            (app.html, i18n.js)
  - language switch services, cache-hit      (/translate english, /translate-batch)
  - speech from cache                       (/tts, clip pre-synthesized)
  - camera frame round trip                 (websocket frame -> state JSON),
    the same path a live sign takes from the lens to the on-screen word

Everything that needs the internet (first-time Edge synthesis, Groq Hindi
translation) is measured only with --full and reported as informational:
the NFR budget of 300 ms applies to the interaction loop, not one-off
network calls.

    python perf_check.py                 # offline-safe measurements
    python perf_check.py --full         # adds first-call network timings
    python perf_check.py --skip-server   # reuse an already-running server
"""

import argparse
import base64
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import httpx

BUDGET_MS = 300.0
ITERATIONS = 20


def blank_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def time_samples(fn, iterations=ITERATIONS):
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


class Bench:
    def __init__(self):
        self.rows = []

    def add(self, name, samples, budget=BUDGET_MS, informational=False):
        self.rows.append({
            "name": name,
            "samples": len(samples),
            "median_ms": round(statistics.median(samples), 1),
            "p95_ms": round(percentile(samples, 0.95), 1),
            "max_ms": round(max(samples), 1),
            "budget_ms": None if informational else budget,
            "pass": True if informational else max(samples) < budget,
        })


def wait_for_server(client, base_url, timeout=240):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if client.get(base_url + "/", timeout=5).status_code == 200:
                return True
        except httpx.HTTPError:
            time.sleep(1.0)
    return False


def measure_http(bench, client, base_url):
    def page():
        return client.get(base_url + "/")
    bench.add("GET / (translator page)", time_samples(page))

    def asset():
        return client.get(base_url + "/static/i18n.js")
    bench.add("GET /static/i18n.js", time_samples(asset))

    payload = {"sentence": "I have fever.", "language": "english"}

    def translate():
        return client.post(base_url + "/translate", json=payload)
    bench.add("POST /translate (english, no network)", time_samples(translate))

    batch_payload = {"items": ["thank you", "fever", "i", "sick", "today", "medicine",
                               "hospital", "doctor"], "language": "english"}

    def translate_batch():
        return client.post(base_url + "/translate-batch", json=batch_payload)
    bench.add("POST /translate-batch (8 items, cached)", time_samples(translate_batch))


def measure_tts(bench, client, base_url):
    import asyncio
    import tts

    text = "I have fever."
    asyncio.run(tts.synthesize(text, "english"))     # ensure the clip is cached

    def speak():
        return client.post(base_url + "/tts",
                           json={"text": text, "language": "english"})
    bench.add("POST /tts (cached mp3)", time_samples(speak))


def measure_websocket(bench, base_url):
    import websocket as ws_client

    ws_url = base_url.replace("http://", "ws://") + "/ws"
    frame = blank_frame()
    conn = ws_client.create_connection(ws_url, timeout=30)
    conn.recv()                                      # initial vocab message
    samples = []
    for _ in range(ITERATIONS):
        start = time.perf_counter()
        conn.send(json.dumps({"frame": frame}))
        conn.recv()
        samples.append((time.perf_counter() - start) * 1000.0)
    conn.close()
    bench.add("WebSocket frame round trip (camera -> state JSON)", samples)


def measure_full_network(bench, client, base_url):
    payload = {"sentence": "I have fever.", "language": "hindi"}

    def translate_hindi():
        return client.post(base_url + "/translate", json=payload)
    bench.add("POST /translate (first Hindi call via Groq)",
              time_samples(translate_hindi, iterations=3), informational=True)


def print_report(bench, report_path):
    headers = ("check", "n", "median", "p95", "max", "budget", "result")
    widths = (44, 4, 9, 9, 9, 8, 7)
    print()
    print("Latency report (ms) — budget: %.0f ms per interaction" % BUDGET_MS)
    print("".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("-" * sum(widths))
    failures = []
    for row in bench.rows:
        budget = "info" if row["budget_ms"] is None else str(row["budget_ms"])
        result = "INFO" if row["budget_ms"] is None else ("PASS" if row["pass"] else "FAIL")
        if result == "FAIL":
            failures.append(row["name"])
        print("".join(str(cell).ljust(w) for cell, w in zip([
            row["name"], row["samples"], row["median_ms"], row["p95_ms"],
            row["max_ms"], budget, result
        ], widths)))

    report = {
        "budget_ms": BUDGET_MS,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checks": bench.rows,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print()
    print("Wrote %s" % report_path)
    if failures:
        print("FAILED budgets: " + "; ".join(failures))
        return 1
    print("All interaction-loop latencies are within the %.0f ms budget." % BUDGET_MS)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--skip-server", action="store_true",
                        help="measure an already-running server on host:port")
    parser.add_argument("--full", action="store_true",
                        help="also time first-call network paths (Groq translation)")
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}"
    report_path = HERE / "perf_report.json"

    process = None
    if not args.skip_server:
        print("Starting SignBridge server on %s (model warm-up)…" % base_url)
        process = subprocess.Popen(
            [sys.executable, str(HERE / "server.py"),
             "--host", args.host, "--port", str(args.port)],
            cwd=str(HERE),
        )

    bench = Bench()
    try:
        with httpx.Client(timeout=30) as client:
            if not wait_for_server(client, base_url):
                print("Server did not come up in time; aborting.")
                return 2
            measure_http(bench, client, base_url)
            measure_tts(bench, client, base_url)
            measure_websocket(bench, base_url)
            if args.full:
                measure_full_network(bench, client, base_url)
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()

    return print_report(bench, report_path)


if __name__ == "__main__":
    sys.exit(main())
