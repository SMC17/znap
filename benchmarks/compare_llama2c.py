#!/usr/bin/env python3
"""znap against karpathy/llama2.c on the same model, greedy, same machine.

  zig build -Doptimize=ReleaseFast
  python3 benchmarks/compare_llama2c.py /path/to/llama2.c models/stories15M.bin

Builds llama2.c with -Ofast -march=native, both without and with OpenMP, runs
everything interleaved, checks that znap's text starts with llama2.c's, and
prints median tokens per second. Linux only (uses taskset).
"""
import os, re, statistics, subprocess, sys, tempfile

RUNS = 7
src, model = sys.argv[1], os.path.abspath(sys.argv[2])
tok = os.path.join(os.path.abspath(src), "tokenizer.bin")
znap = os.path.abspath("zig-out/bin/generate")
tmp = tempfile.mkdtemp()
for name, extra in (("c", []), ("c_omp", ["-fopenmp"])):
    subprocess.run(["gcc", "-Ofast", "-march=native", *extra, "-o", f"{tmp}/{name}",
                    os.path.join(src, "run.c"), "-lm"], check=True)


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    both = p.stdout + p.stderr
    speed = re.search(r"([\d.]+) tok/s", both) or re.search(r"tok/s: ([\d.]+)", both)
    return float(speed[1]), p.stdout.split("achieved tok/s")[0].strip()


cases = {
    "1 core": {"znap": ["taskset", "-c", "0", znap, model, "-t", "0", "-n", "256", "-k", tok],
               "llama2.c": ["taskset", "-c", "0", f"{tmp}/c", model, "-t", "0.0", "-n", "256", "-z", tok]},
    "all cores": {"znap": [znap, model, "-t", "0", "-n", "256", "-k", tok],
                  "llama2.c OpenMP": [f"{tmp}/c_omp", model, "-t", "0.0", "-n", "256", "-z", tok]},
}
print(f"{os.cpu_count()} logical CPUs, median of {RUNS} interleaved runs")
for label, engines in cases.items():
    got = {k: [] for k in engines}
    text = {}
    for _ in range(RUNS):
        for k, cmd in engines.items():
            speed, text[k] = run(cmd)
            got[k].append(speed)
    ours, theirs = text.values()
    if not (ours.startswith(theirs) or theirs.startswith(ours)):
        sys.exit("the two generated different text, speeds are not comparable")
    for k, v in got.items():
        print(f"{label:10} {k:16} {statistics.median(v):7.1f} tok/s  ({min(v):.0f} to {max(v):.0f})")
