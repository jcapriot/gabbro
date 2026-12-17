# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# /// script
# dependencies = ["numpy", "zarr>=3.1", "numcodecs==0.17.1", "pcodec==1.1.0"]
# ///
"""Compare Rust gb window writes and warm reads on a chosen filesystem."""

import argparse
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile
from time import perf_counter

import numpy as np
import zarr

from zarr_lossless import gathers

PRESETS = ["none", "portable", "fast", "compact", "pcodec"]


def measure(gb, root, preset, source, verify):
    store = root / preset
    start = perf_counter()
    subprocess.run(
        [gb, "window", f"--compression={preset}", root / "in.rsf", store], check=True
    )
    written = perf_counter()
    files = [p for p in store.rglob("*") if p.is_file()]
    for path in files:
        with path.open("r+b") as f:
            os.fsync(f.fileno())
    flushed = perf_counter()
    subprocess.run(
        [gb, "window", "--format=rsf", store], stdout=subprocess.DEVNULL, check=True
    )
    read = perf_counter()
    if verify:
        arr = zarr.open_array(str(store), mode="r")
        for i in range(0, len(source), arr.chunks[0]):
            rows = slice(i, i + arr.chunks[0])
            if arr[rows].tobytes() != source[rows].tobytes():
                raise ValueError(f"{preset} failed Python readback")
    size = sum(p.stat().st_size for p in files)
    chunks = len(files) - 1  # one zarr.json
    shutil.rmtree(store)
    return size, chunks, written - start, flushed - start, read - flushed


def bench(args, name, data):
    with tempfile.TemporaryDirectory(dir=args.directory) as directory:
        root = Path(directory)
        with (root / "samples").open("wb") as f:
            for _ in range(args.repeat):
                data.tofile(f)
            os.fsync(f.fileno())
        shape = len(data) * args.repeat, data.shape[1]
        source = np.memmap(root / "samples", dtype="=f4", mode="r", shape=shape)
        (root / "in.rsf").write_text(
            f'n1={shape[1]} n2={shape[0]} data_format="native_float" in="samples"\n'
        )
        results = {k: [] for k in PRESETS}
        for i in range(args.rounds):
            j = i % len(PRESETS)
            for key in PRESETS[j:] + PRESETS[:j]:
                results[key].append(measure(args.gb, root, key, source, i == 0))
        for key, runs in results.items():
            size, chunks, write, sync, read = map(median, zip(*runs))
            mib = source.nbytes / 2**20
            print(
                name,
                key,
                int(size),
                int(chunks),
                round(mib / write),
                round(mib / sync),
                round(mib / read),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", default=".")
    parser.add_argument("--gb", default="rust/target/release/gb")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--repeat", type=int, default=32, help="copies of each input gather"
    )
    parser.add_argument("--input", help="2D native float32 .npy, one row per trace")
    args = parser.parse_args()
    if min(args.repeat, args.rounds) < 1:
        parser.error("repeat and rounds must be positive")
    print("input preset store_bytes chunks write_MiB_s fsync_MiB_s warm_read_MiB_s")
    if args.input:
        data = np.load(args.input, mmap_mode="r")
        if data.ndim != 2 or data.dtype != np.float32 or not data.size:
            parser.error("expected nonempty 2D native float32 input")
        bench(args, args.input, data)
    else:
        for name, data in gathers():
            bench(args, name, data)
