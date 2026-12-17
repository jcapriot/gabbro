# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# /// script
# dependencies = ["numpy", "numcodecs==0.17.1", "pcodec==1.1.0"]
# ///
"""Run uv run benchmarks/zarr_lossless.py [gather.npy ...].

Measure single-thread codec throughput without storage or Zarr metadata.
Each input file is one representative float32 chunk in storage order.
"""

import sys
import numpy as np
from time import perf_counter
from statistics import median


def gathers():
    rng = np.random.default_rng(52)
    x = np.linspace(-1, 1, 512)[:, None]
    t = np.arange(4096) * 0.002
    a = np.zeros((512, 4096))
    for t0 in rng.uniform(0.25, 7.8, 65):
        u = np.pi * 25 * (t - np.hypot(t0, x * 0.9))
        a += rng.normal() * (1 - 2 * u * u) * np.exp(-u * u)
    a /= np.std(a)
    noise = rng.standard_normal(a.shape)
    for name, data in [
        ("noisy", a + 0.1 * noise),
        ("muted", np.where(t < np.hypot(0.5, 3 * x), 0, a + 0.1 * noise)),
        ("low_noise", a + 0.01 * noise),
    ]:
        yield name, data.astype("<f4")


if __name__ == "__main__":
    import numcodecs as nc

    nc.blosc.set_nthreads(1)
    codecs = dict(zstd1=nc.Zstd(1), zstd3=nc.Zstd(3))
    for c in ["lz4", "zstd"]:
        for shuffle in [1, 2]:
            codecs[c + ["", "-byte", "-bit"][shuffle]] = nc.Blosc(
                cname=c, clevel=3, shuffle=shuffle, typesize=4
            )
    for level in (1, 3, 8, 12):
        codecs[f"pcodec{level}"] = nc.PCodec(level=level)
    inputs = ((p, np.load(p)) for p in sys.argv[1:]) if sys.argv[1:] else gathers()
    print("input codec saved_pct encode_MiB_s decode_MiB_s")
    for name, a in inputs:
        if a.dtype != np.dtype("<f4") or not a.size:
            raise ValueError("Expected nonempty little-endian float32 data")
        a = np.ascontiguousarray(a)
        mib = a.nbytes / 2**20
        raw = a.tobytes()
        for label, codec in codecs.items():
            enc, dec = [], []
            for i in range(6):
                start = perf_counter()
                b = codec.encode(a)
                mid = perf_counter()
                out = codec.decode(b)
                end = perf_counter()
                if memoryview(out).cast("B") != raw:
                    raise ValueError(f"{label} failed byte comparison")
                enc.append(mid - start)
                dec.append(end - mid)
            print(
                name,
                label,
                round(100 * (1 - len(b) / len(raw)), 2),
                round(mib / median(enc[1:])),
                round(mib / median(dec[1:])),
            )
