# Lossless Zarr v3 I/O

From the repository root, build the release CLI and run the two benchmarks.

```sh
cargo build --release --manifest-path rust/Cargo.toml -p gabbro-cli
uv run benchmarks/zarr_lossless.py
RAYON_NUM_THREADS=8 uv run benchmarks/zarr_disk.py
```

The first measures codecs in memory. The second times complete CLI processes on
the selected filesystem. For a shared filesystem, run inside a Slurm allocation
with a writable scratch directory and a representative two-dimensional float32
array in trace-major order. Set the thread count to match the allocation.

```sh
RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} uv run benchmarks/zarr_disk.py \
    --directory "$SCRATCH" --input shots.npy --repeat 1 --rounds 5
```

The benchmark creates temporary input and output files in that directory.
Allow space for both. The input is reused and likely cached. On each preset's
first run Python Zarr checks every output chunk byte for byte against the input.

## Local results

Apple Silicon, eight Rayon workers, five rounds with rotating preset order.
Each store holds 32 copies of an 8 MiB synthetic float32 gather in separate
chunks. The noisy and low-noise gathers add Gaussian noise at 10% and 1%
of signal standard deviation. The muted gather zeros early samples of the
noisy input. Repetition does not allow compression across chunks.

Rates are median logical MiB/s. Write includes reading RSF and running an
identity window. Sync includes the write, file enumeration and an fsync on
each output file. This does not guarantee physical media persistence.
Read is an immediate warm read through the same window to packed RSF on
the null device. Neither timing isolates device bandwidth.

| Gather | Preset | Store MiB | Write | Sync | Warm read |
| --- | --- | ---: | ---: | ---: | ---: |
| Noisy | none | 256.00 | 3160 | 3084 | 4248 |
| Noisy | portable | 240.92 | 2522 | 2478 | 3134 |
| Noisy | fast | 226.65 | 2686 | 2633 | 3419 |
| Noisy | compact | 224.56 | 1636 | 1617 | 3163 |
| Noisy | pcodec | 218.13 | 1399 | 1386 | 3310 |
| Muted | none | 256.00 | 3248 | 3172 | 4278 |
| Muted | portable | 193.84 | 2528 | 2474 | 3309 |
| Muted | fast | 185.75 | 2686 | 2616 | 3406 |
| Muted | compact | 177.04 | 1437 | 1423 | 3201 |
| Muted | pcodec | 180.29 | 1502 | 1487 | 3399 |
| Low noise | none | 256.00 | 3201 | 3122 | 4268 |
| Low noise | portable | 243.24 | 2523 | 2463 | 3159 |
| Low noise | fast | 228.30 | 2733 | 2682 | 3391 |
| Low noise | compact | 222.80 | 1676 | 1658 | 3150 |
| Low noise | pcodec | 221.41 | 1375 | 1362 | 3313 |

## Estimated remote full reads

For the noisy gather, add the measured warm read time to store MiB divided
by effective bandwidth in MiB/s. Times below are seconds. This simple model
assumes serial transfer and processing, with no extra per-request latency.

| Preset | 100 MiB/s | 500 MiB/s | 1000 MiB/s | 2500 MiB/s |
| --- | ---: | ---: | ---: | ---: |
| none | 2.620 | 0.572 | 0.316 | 0.163 |
| portable | 2.491 | 0.564 | 0.323 | 0.178 |
| fast | 2.341 | 0.528 | 0.302 | 0.166 |
| compact | 2.327 | 0.530 | 0.305 | 0.171 |
| pcodec | 2.259 | 0.514 | 0.295 | 0.165 |

All presets still require 32 chunks for this full read. Compression reduces
payload bytes without changing the chunk count. S3 request latency, caching,
overlap between workers and contention on shared storage can change the ranking.
The Rust CLI benchmark uses filesystem paths. No S3 or Slurm measurements
were made. For sparse trace windows also measure the chunks fetched per query.
