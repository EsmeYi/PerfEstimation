"""Re-run llvm-mca on the stored assembly of self-contained test functions and compare with the stored labels.

The 2,346 functions listed in results/supplement/label_recheck.jsonl are the test functions whose stored assembly
contains exactly one function, has no calls, PLT/GOT references or indirect jumps, assembles to an object without
undefined symbols, and whose parameters are scalar or pointer types. For each, llvm-mca 18.1.8 is re-run with the
labeling settings (-mcpu=skylake, 100 iterations) and its IPC and total cycles are compared with the stored label.
Requires the raw test split (python3 tools/download_artifacts.py --group data) and llvm-mca 18.1.8 on PATH or in LLVM_BIN.
"""

import argparse, json, os, re, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

P = Path(__file__).resolve().parents[1]
REFERENCE = P / "results/supplement/label_recheck.jsonl"


def mca(asm, binary):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "f.s"
        f.write_text(asm)
        out = subprocess.run(
            [
                binary,
                "-mtriple=x86_64-unknown-linux-gnu",
                "-mcpu=skylake",
                "-iterations=100",
                str(f),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=True,
        ).stdout
    g = lambda k: float(re.search(k + r":\s+([\d.]+)", out).group(1))
    return g("IPC"), g("Total Cycles")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=P / "data/raw/test.jsonl")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    binary = (
        str(Path(os.environ["LLVM_BIN"]) / "llvm-mca") if "LLVM_BIN" in os.environ else "llvm-mca"
    )
    version = subprocess.run(
        [binary, "--version"], stdout=subprocess.PIPE, universal_newlines=True
    ).stdout
    if "18.1.8" not in version:
        print(
            "Warning: labels were produced with llvm-mca 18.1.8; found:",
            version.strip().splitlines()[0:2],
        )
    ref = {r["id"]: r for r in map(json.loads, REFERENCE.open())}
    rows = [r for r in map(json.loads, a.test.open()) if r["id"] in ref]
    if len(rows) != len(ref):
        raise RuntimeError(f"Found {len(rows)} of {len(ref)} reference functions in {a.test}")
    with ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(lambda r: (r, mca(r["asm"], binary)), rows))
    same = sum(
        abs(ipc - r["ipc"]) < 0.011 and cycles == r["total_cycles"] for r, (ipc, cycles) in results
    )
    print(
        f"{same} of {len(results)} stored labels reproduced (IPC to stored precision, identical total cycles)."
    )


if __name__ == "__main__":
    main()
