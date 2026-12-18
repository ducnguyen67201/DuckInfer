"""Measure how an arriving prompt affects an active CPU chat on macOS or Linux."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
from threading import Event
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from chat_cpu_roundtrip_test import (
    PREFIX_CACHE_MIB, chat_body, check_server, check_sse_headers, post_chat, read_sse_event,
)


PROMPT_A = "Count from 1 to 200, separated by commas. Start immediately with 1 and keep counting."
# (A output budget, repeated words in B). The longer A can stay active through all 17 chunks at 64.
CASES = {"solo": (22, 0), "short": (22, 16), "long": (22, 1024), "longer-a": (32, 1024)}
CAP_ENV = "DUCKINFER_PREFILL_CHUNK_TOKENS"


def stream(port, model, prompt, budget, on_first=None):
    body = chat_body(model, prompt, budget, temperature=0, repetition_penalty=1, stream=True,
                     stream_options={"include_usage": True})
    events = []
    usage = None
    submitted = []
    start = perf_counter()
    with post_chat(port, body, on_submit=lambda: submitted.append(perf_counter()), timeout=90) as response:
        check_sse_headers(response)
        while (raw := read_sse_event(response)) != b"[DONE]":
            stamp = perf_counter()
            data = json.loads(raw)
            assert "error" not in data, data
            if data.get("usage"):
                usage = data["usage"]
            for choice in data["choices"]:
                text = choice["delta"].get("content")
                if text:
                    events.append((stamp, text))
                    if len(events) == 1 and on_first:
                        on_first()
        end = perf_counter()
    assert events and usage, (events, usage)
    return dict(start=start, submitted=submitted[0], first=events[0][0], last=events[-1][0], end=end,
                text="".join(text for _, text in events), usage=usage,
                gaps_ms=[1000 * (b[0] - a[0]) for a, b in zip(events, events[1:])])


def peak_rss_mib(pid, stop):
    # ps reports resident memory in KiB. Sample the engine process, excluding the HTTP gateway.
    peak = 0
    while True:
        peak = max(peak, int(subprocess.check_output(["ps", "-o", "rss=", "-p", pid])))
        if stop.wait(0.1):
            return peak / 1024


def trial(port, model, pid, case):
    budget, words = CASES[case]
    prompt_b = "Reference:" + " alpha" * words + "\nPrint the numbers 1 to 50 in order, starting at 1."
    stop = Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = []

        def submit_b():
            pending.append(pool.submit(stream, port, model, prompt_b, 4))

        peak = pool.submit(peak_rss_mib, pid, stop)
        try:
            a = stream(port, model, PROMPT_A, budget, submit_b if words else None)
            b = pending[0].result() if words else None
        finally:
            stop.set()

    assert a["gaps_ms"], "A needs at least two nonempty text events"
    # B must arrive while A is streaming. It may produce its first text after A finishes.
    if b:
        assert a["first"] <= b["submitted"] < a["last"], "No overlap at submission"
    duration = max(a["end"], b["end"] if b else 0) - a["start"]
    count = sum(s["usage"]["completion_tokens"] for s in (a, b) if s)
    metrics = dict(a_max_gap_ms=max(a["gaps_ms"]), a_total_ms=1000 * (a["end"] - a["start"]),
                   output_tokens_per_s=count / duration, peak_engine_rss_mib=peak.result())
    if b:
        metrics["b_first_text_ms"] = 1000 * (b["first"] - b["start"])
    return dict(case=case, metrics=metrics, a=a, b=b)


def rotate(items, index):
    offset = index % len(items)
    return items[offset:] + items[:offset]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("checkpoint", type=Path, help="Local Qwen2.5-0.5B-Instruct snapshot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--caps", type=int, nargs="+", default=[0, 64, 128, 256])
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1 or min(args.caps) < 0:
        parser.error("Enable Python assertions, use positive repeats and nonnegative caps")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(checkpoint=args.checkpoint.resolve().name, platform=platform.platform(),
                  binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(), runs=[], medians=[])
    expected = {}
    for repeat in range(args.repeats):
        for cap in rotate(args.caps, repeat):
            # Each cap starts a fresh server with identical warmup and workload order in this round.
            pids = []
            applied = []

            def on_log(line):
                if match := re.search(r"Engine PID: (\d+)", line):
                    pids.append(match[1])
                if match := re.search(r"prefill_chunk_tokens=(\d+)", line):
                    applied.append(int(match[1]))

            def run(port, model):
                assert applied == [cap], f"Expected prefill cap {cap}, server reported {applied}"
                stream(port, model, PROMPT_A, 6)
                for case in rotate(args.cases, repeat):
                    row = trial(port, model, pids[0], case)
                    for role, key in (("a", CASES[case][0]), ("b", CASES[case][1])):
                        if result := row[role]:
                            output = result["text"], result["usage"]
                            assert expected.setdefault((role, key), output) == output, (cap, case, role, output)
                    report["runs"].append(dict(repeat=repeat + 1, cap=cap, **row))
                    args.output.write_text(json.dumps(report))
                    print(repeat + 1, cap, case, row["metrics"], flush=True)

            check_server(args.binary.resolve(), str(args.checkpoint.resolve()), run, device="cpu", on_log=on_log,
                         memory_options=("--cpu-kv-cache-mib", "64"),
                         env={**os.environ, CAP_ENV: str(cap), PREFIX_CACHE_MIB: "0", "NO_COLOR": "1"})

    for cap in args.caps:
        for case in args.cases:
            rows = [r["metrics"] for r in report["runs"] if r["case"] == case and r["cap"] == cap]
            report["medians"].append(dict(cap=cap, case=case, trials=len(rows),
                                          **{key: median(r[key] for r in rows) for key in rows[0]}))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["medians"], indent=2))


if __name__ == "__main__":
    main()
