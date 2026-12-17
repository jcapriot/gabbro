# Rust spike

A library-first Rust core for gabbro, with five tools ported: `window`, `smooth`, `fft1`, `bandpass` and `transp`. The point of the spike is to check three things before porting anything else: that a Rust core can produce the same files as the C tools, that Python can call the same kernels in process on numpy arrays, and how the speed compares. Once it did match them byte for byte, I let it stop matching where C's choices were only C's (see the results below).

The motivation is in the outside review notes (`gabbro-review.md` and `gabbro-rust-core.md`, shared separately). In short, the C tools are only reachable as command-line programs, and RSF files are the only way tools pass data to each other.

## Layout

- `gabbro-core`, in layers that only depend downward:
  - the model: `Axis` and `Meta` (a hypercube's axes, free keys and history), with no knowledge of any file format;
  - `kernels`: each tool's numerics as plain functions over slices with axis 1 fastest, generic over `f32` and `f64` (`Real` is only a name for the num-traits bounds a kernel needs), plus the tool's rule from one `Meta` to the next;
  - `pipeline`: a chain of tools in one pass (the one layer that uses both `kernels` and `io`). A step is its options (`StepSpec`); starting it on a header checks the input and returns the output header and the running step (`TraceRun` or `WholeRun`), so a step cannot run unstarted. Steps that work on whole traces are fused a block at a time; a step that needs the whole cube is a barrier that holds what reaches it in memory, within the memory budget.
  - `io`: everything about files. `dtype` (the element types, int8 to complex128, always host order in memory), `block` (samples in memory), `rsf` (the header grammar, `Header`, `RsfIn` and `RsfOut`, `data_format` with its xdr and ascii encodings, and where a split binary goes), `zarr`, `arrow`, `any` (`Reader` and `Writer`, which pick the container) and `stream` (what's behind stdin and stdout, and paths in their ordinary form). Anything RSF-only (nine axes at most, `data_format`, which keys it reserves) stays in `rsf`, and a cube RSF can't hold is refused when the RSF writer is made.
- `gabbro-cli`: a library (each tool's `clap` command and its pipeline step, so the Python bindings parse steps the same way) and the `gb` command, one `clap` subcommand per tool (`gb window --f=1=300 --n=1=400 in.zarr out.zarr`), with per-axis options as `AXIS=VALUE`. A named output is a Zarr store unless it ends in `.rsf` (or `.arrows`), a pipe carries an Arrow IPC stream, and stdin takes either. `--format=zarr|arrow|rsf` overrides all of that, and is how `-` (stdin and stdout) gets a format, as in `gb transp - - --format=rsf`. An RSF output is packed unless `--rsf-reldatapath` or `--rsf-absdatapath` says where its samples go. Every option that takes a value takes it after an `=` (`--n=1=256`, `--out=x.rsf`), never as the next word, which keeps it close to the C tools' `key=value`. The one short option, `-o`, takes its file either way. `rust/compat/gb` maps `pack=` and `binary=beside` and adds `--format=rsf` to every call, since the C tools write RSF to any name and pipe. What stdout happens to be redirected onto doesn't pick the format, so `gb x < in.rsf > out.rsf` needs `--format=rsf`.
- `gabbro-py`: PyO3 bindings, built with maturin into one `abi3` wheel per platform (`import gabbro_rs`), split like the core: `cube` (the `Cube` and `Axis` classes), `io` (`open` and numpy's dtypes), `arrays` (borrowing numpy arrays), `slabs` (reading any other storage a slab at a time) and `pipeline` (`chain` and one function per tool, made from the CLI's registry).
- `compat/gb`: a test adapter, not part of the product. It puts the old `key=value` command line in front of the Rust tools so the existing test suites run unchanged against a mixed build.

## Building and testing

It needs Rust 1.98 or newer (edition 2024).

```sh
cd rust
cargo build --release                # target/release/gb (gabbro-py builds only under maturin)
cargo test -p gabbro-core
uvx maturin build --release -m gabbro-py/Cargo.toml -o wheels
```

The reference suite runs the C suite against a mixed build: the five ported tools go to Rust through the adapter, everything else to the C `gb`.

```sh
make                                 # the C tools, in build-make/
mkdir -p /tmp/mixed && ln -sf "$PWD/rust/compat/gb" /tmp/mixed/gb
GB_C="$PWD/build-make/gb" python3 tests/tools/test_reference.py --build /tmp/mixed
```

## Results (2026-12-01)

The reference suite passes on both machines tested: 1111 checks, 0 failed (the 5 skips are optional Python dependencies and OpenMP, none in the ported tools). That is on macOS arm64 (Apple M5 Pro, Apple clang) and on Linux x86-64 (i9-14900K, gcc 15 with OpenMP).

After merging main in early December (where `window` and `transp` learned the row names of a header table, `bandpass` took double, and `fft1` refuses lengths an int can't hold), it gives 1530 checks with 1 failed on the Mac. The failure is `bandpass holds a float input as float`, which compares the peak memory of a float and a double run and expects the double one to be larger by a block of traces. That holds for C, which keeps four traces a thread whatever the type. The Rust pipeline sizes a block in bytes (8 MB), so a float block holds twice the traces and the two peaks come out the same. The float samples still stay float there, so I think the check is right about C and doesn't apply to the port.

Byte parity against the C tools on 2026-12-01, on packed outputs (header and binary), before the changes in the next section:

- `window` and `transp` move bytes without arithmetic, so their output is identical in every case tested (386 parity cases for `transp`, element sizes 1 to 16).
- `smooth` is identical on both platforms. Apple clang fuses `acc += w*x` into a fused multiply-add on arm64 and gcc does not on x86-64, so the C output itself differs between the two. The port follows the local rule (`mul_add` on aarch64 only) to stay identical to the C build beside it. It would be cleaner to pick one rule everywhere.
- `fft1` and `bandpass` replace PocketFFT with `realfft`. Small and medium cases are identical. On large inputs a handful of values differ by 1 ulp (53 of 125M for `fft1` and 12 of 250M for `bandpass` on the Mac).

Since then (2026-12-05) the port no longer tries to match C where that was only about C:

- `smooth` is two box sums instead of a sum over every lag, so it costs the same whatever `rect` is (`rect1=500` on 20M samples went from 1.24 s to 0.04 s, small boxes are a few ms slower). It agrees with C to about an ulp, and the per-platform fused multiply-add is gone. The boxes were running sums at first, and are now summed in blocks as main's C does (a suffix sum of one block plus a prefix sum of the next), which only ever adds the samples in a box: a running sum kept the rounding of a 1e30 sample for the rest of the line. That's the same speed. The smooth rows in the tables above are the old kernel.
- `fft1 --opt` and `bandpass` pad to the next even length with no prime factor past 31, which `realfft` runs about as fast as one past 11.
- The element type is `Dtype` (int8 to uint64, float32 and 64, complex64 and 128). A store and a stream hold all of them, `window` and `transp` move any of them, and RSF refuses a type with no `data_format` when the writer is made. An `xdr_float` input is written back native, and `ascii_float` is read.
- Header keys are ints, floats or strings, a store keeps them (and `d` and `o`) as JSON numbers (store version 2), stray axis keys past the last axis are dropped, and C's int limits on counts and lengths are gone outside RSF's own header.
- `window`'s `min=` and `max=` land on the right sample far from the origin. With eastings at a millimeter spacing, C (and the port before) started one sample late.
- stdout redirected onto a `.rsf` file is an arrow stream unless `--format=rsf` says otherwise.
- (2026-12-07) Every long option takes its value after `=` (`--rect=1=5`, `--out=x.rsf`), closer to the C tools' `key=value`, and a value given as the next word is refused. The short `-o` takes its file either way. Messages start with the tool's name (`window: ...`), and in a chain a note on the input comes from the step that read it.
- (2026-12-07) An RSF output is packed unless asked otherwise, and `GB_DATAPATH` is no longer read. Two options give the samples a file of their own, named by what goes in `in=`. `--rsf-reldatapath[=DIR]` puts them at `DIR/<name>@` relative to the header (beside it with no `DIR`, and `..` is fine), so a project directory can be moved or copied whole. `--rsf-absdatapath[=DIR]` puts them in a mirror of the header's directory under `DIR` with an absolute `in=`, and with no `DIR` uses `gabbro/rsf` in the user's cache directory (`~/Library/Caches` on macOS, `$XDG_CACHE_HOME` or `~/.cache` on Linux, `%LOCALAPPDATA%` on Windows), which no timer cleans the way a temp directory gets cleaned. Both take their value after `=`, so a positional file is never read as one. In Python they're the `reldatapath=` and `absdatapath=` keywords (a directory, or `True` for the default). The compat shim keeps the C rule for the reference suite by passing `GB_DATAPATH` on as `--rsf-absdatapath` for a named output that isn't `pack=y`.

The reference suite gave 1530 checks with the same 1 failure through those changes, since it compares C and Rust within a tolerance where the arithmetic differs. After merging main on 2026-12-07 it had 4126 checks and 149 failed against the mixed build, 148 of them for behavior main added. The port now has that behavior: the epoch and coord keys move with their axes in `transp` and `window` (#367), `smooth` sums its boxes in blocks, `window` writes an untouched `d` or `o` as read and a derived origin as the decimal it names (#294, #268), a `d` or `o` that isn't a number is read as its default with a one-line note (#373), and the shim reads C's `-i`, `input=`, `-o`, `output=` and `out=`. 20 fail, the same 20 on macOS arm64 and on Linux x86-64 (i9-14900K, gcc 15), each one on purpose: C reads one input and quietly leaves a second file out where the port refuses it (10), the type refusals are checked against C's exact wording, which would be wrong for tools that also take double (6), `smooth mem=` on axis 1 has nothing to refuse because the port streams it (3), and the bandpass peak memory check from before (1).

After merging main again on 2026-12-14 the suite has 4681 checks. The port follows main's two `window` fixes (a bound on a sample's coordinate keeps it however large the origin, allowing at most a hundredth of a sample for rounding, #480, and an explicit `f` or `n` wins over `min` or `max` on a falling axis too, #484). 20 checks fail on purpose, as listed in `rust/compat/departures.txt` (`smooth mem=` now has a fourth, for a double input), and the bandpass peak memory check is marked there as one that may go either way: main now takes it on one thread, where the port's float and double runs peak about the same. On Linux arm64 two `pairasym` S9 checks also fail. That tool is Python, so it isn't the port's: its traces are exactly even, the peaks at plus and minus 0.5 s tie, and numpy on arm64 breaks the tie the other way.

Speed on 1 GB of float32 (n1=2000, n2=125000), file in and file out, best of 3, with `RAYON_NUM_THREADS` and `OMP_NUM_THREADS` setting the threads. On macOS arm64 (6 performance and 12 efficiency cores), where the C build has no OpenMP, so C runs on one core:

| tool | C (1) | Rust (1) | Rust (4) | Rust (8) | Rust (18) |
|---|---|---|---|---|---|
| window | 0.39 s | 0.08 s | 0.08 s | 0.08 s | 0.08 s |
| smooth (rect1=10 rect2=3) | 6.82 s | 3.04 s | 0.97 s | 0.63 s | 0.45 s |
| fft1 | 0.49 s | 0.91 s | 0.33 s | 0.26 s | 0.20 s |
| bandpass (flo=5 fhi=60) | 1.00 s | 1.58 s | 0.51 s | 0.36 s | 0.26 s |
| transp (plane=12) | 1.67 s | 0.28 s | 0.20 s | 0.19 s | 0.19 s |

On Linux x86-64 (8 P-cores and 16 E-cores, not pinned), where the C build has OpenMP:

| tool | C (1) | Rust (1) | C (8) | Rust (8) | C (24) | Rust (24) |
|---|---|---|---|---|---|---|
| window | 0.29 s | 0.16 s | 0.28 s | 0.16 s | 0.29 s | 0.16 s |
| smooth | 13.09 s | 3.80 s | 13.11 s | 1.19 s | 13.11 s | 1.00 s |
| fft1 | 0.78 s | 0.66 s | 0.38 s | 0.50 s | 0.34 s | 0.36 s |
| bandpass | 1.43 s | 0.92 s | 0.48 s | 0.39 s | 0.37 s | 0.34 s |
| transp | 1.36 s | 0.43 s | 1.36 s | 0.31 s | 1.35 s | 0.31 s |

`window`, `smooth` and `transp` are faster from better algorithms alone, and only `fft1` and `bandpass` are threaded in the C tools. On x86-64 both FFT tools level off near 0.35 s for C and Rust alike past 8 threads, which I think is the cost of reading and writing 1 GB rather than compute (the Rust `fft1` at 8 threads is noise from running unpinned). `transp` and `window` are bound by memory bandwidth, so threads barely help them.

The FFT tools are slower than C on one Mac core. That comes from rustfft: its NEON planner uses the generic mixed-radix algorithm with scalar transposes at lengths with factors of 5 (common trace lengths, like 2000), while its AVX planner has fast kernels for them, so on x86-64 `realfft` is already 1.5 to 2x faster than PocketFFT. rustfft's master branch (upstream PR #210, not yet released) moves the NEON planner to its RadixN algorithm. Patched to that commit, the transform at n=2000 is about 2.5x faster on the Mac and slightly ahead of PocketFFT, and on one core `bandpass` matched C (0.91 s against 0.93 s) and `fft1` came down to 0.66 s (both measured before the switch to `bytemuck` below). The reference suite passes with the patch too. The branch stays on the released 6.4.1 until a release includes it.

Reading samples with `bytemuck` (borrowed straight from the memory map when native and aligned, else read straight into the sample buffer) took the per-sample decode off the main thread. That alone made one core 8 to 15% faster on the FFT tools, and on 18 cores it took `fft1` from a 1.7x to a 4.6x speedup and `bandpass` from 2.5x to 6.0x.

Calling a tool from Python on a numpy array (in process) against writing an RSF file, running the tool, and reading the result back (subprocess), best of 5:

| case | C subprocess | Rust subprocess | Rust in process |
|---|---|---|---|
| smooth, 0.4 MB | 12.9 ms | 11.8 ms | 0.20 ms |
| bandpass, 0.4 MB | 13.0 ms | 11.8 ms | 0.17 ms |
| smooth, 64 MB | 183 ms | 88 ms | 8.8 ms |
| bandpass, 64 MB | 96 ms | 97 ms | 10.4 ms |

The in-process results are identical to the Rust CLI's.

## Pipelines

`bandpass`, `fft1`, `window` and `smooth` run as one-step pipelines (`gabbro_core::pipeline`), and their output is byte-identical to before. `gb chain` runs several tools as one pipeline in one process:

```sh
gb chain shots.rsf spec.rsf -- bandpass --flo=5 --fhi=60 : window --n=1=256 : fft1
```

Each step takes the tool's own options and writes its history line. Steps that work on whole traces (`bandpass`, `fft1`, `window`, `smooth` along axis 1) are fused, so a block of traces is read once and goes through all of them before it is written, and no intermediate file or pipe exists. `transp` and `smooth` along a slower axis need the whole cube, so what reaches them is held in memory and streaming resumes after them. The memory that takes (the cube and its working copy) is checked against the budget before anything is read or written, and `--mem` (gigabytes, on `gb chain` and `gb smooth`) raises it. Blocks are sized by the widest trace anywhere in a run of steps, so `fft1 --n1` padding short traces stays a few megabytes at a time. Each step gives its result the type the tool would write, so a chain writes the same samples, axes and keys as the tools piped together (checked on 15 chains, including ones through `transp`). From Python, `gr.chain("shots.rsf", "bandpass --flo=5 --fhi=60", "window --n=1=256", "fft1", out="spec.rsf")` runs the same pipeline with the same parser, with the GIL released; a path is read by the core, and without `out` the result comes back as a cube.

`bandpass -> window -> fft1` on 1 GB of float32 (n1=2000), best of 3:

| | Mac, all cores | Mac, 1 thread | x86-64, 24 threads | x86-64, 1 thread |
|---|---|---|---|---|
| C tools, piped | 1.02 s | 1.00 s | 0.68 s | 1.61 s |
| C tools, files between | 2.00 s | 2.01 s | 1.04 s | 2.22 s |
| Rust tools, piped | 0.62 s | 2.01 s | 1.57 s | 1.99 s |
| Rust tools, files between | 0.61 s | 2.08 s | 1.21 s | 1.76 s |
| `gb chain` | 0.42 s | 1.83 s | 0.71 s | 1.30 s |
| Python `gr.chain(..., out=)` | 0.41 s | | 0.60 s | |
| Python, one function per tool | 0.34 s | | 0.77 s | |

The Mac's C build has no OpenMP, so its C rows are one thread either way, and its single-thread Rust rows still carry rustfft's aarch64 gap. Fusing is about 1.5x faster than piping the Rust tools on the Mac and 2.2x on x86-64. The piped Rust tools are slow on x86-64, I think because three processes each start a 24-thread rayon pool on 32 hardware threads and the idle workers spin while each waits on its pipe; a chain doesn't have that problem. In a chain the reading and writing are done on one thread between the parallel steps, so overlapping them with the compute is the next thing to try. The in-memory Python functions are fastest on the Mac but need the whole cube (and each intermediate) in memory, which a chain never does.

## Python notes

The package is `gabbro_rs`, the extension (`gabbro_rs._gabbro_rs`, also reachable as `gabbro_rs.kernels`) re-exported by a two-line Python package. Each function takes a plain array or a cube. A plain array gives back a plain array. A `Cube`, an RSF file object from `gabbro.io.rsf`, or a path gives back a `Cube` whose axes and keys are updated the way the `gb` tool updates its header, with a history line for the call:

```python
import gabbro_rs as gr
spec = gr.fft1(gr.window(gr.bandpass("shots.rsf", flo=5, fhi=60), n={1: 256}))
spec.axes[0]          # Axis(n=129, d=0.9765625, o=0, label='Frequency', unit='Hz')
spec.write("spec.rsf")
```

That gives the same axes, keys and samples as `gb bandpass --flo=5 --fhi=60 shots.rsf | gb window --n=1=256 | gb fft1`, without the subprocesses or the intermediate files (`gabbro-py/tests/test_cube.py` checks each function against the tool).

`Cube` and `Axis` are Rust classes. A `Cube` is the core's `Meta` (axes, free keys and history: a header without the format and the binary's location) plus its storage, which is any array-like (numpy, memmaps included, a `zarr.Array`, h5py, dask). Each tool's header rules are one core function from `Meta` to `Meta` (`fft1::forward_meta`, `fft1::inverse_meta`, `window::window_meta`, `transp::transp_meta`), and both the `gb` tools and the Python functions call them, so the two can't drift apart (the CLI's output was byte-identical to before the change). A key's value is an int, a float or a string, and RSF writes a string quoted and a number bare. `gr.open` maps the samples where the core's reader says they are, and `Cube.write` uses the core's writer. `Axis` is immutable and `keys`/`history` hand back copies, so a changed cube comes from `cube.replace(...)`. Both classes pickle.

- A native, C-contiguous, aligned float32 or float64 array is used in place, including a read-only `np.memmap` from `gabbro.io.rsf`. The GIL is released while a kernel runs.
- Anything else is converted once with `np.require(a, dtype, ["C", "A"])`: a packed RSF memmap (its binary follows a header of any length, so it's often misaligned for float32), a big-endian `xdr_float` memmap, a strided or Fortran-ordered view, ints and lists. The checks use rust-numpy's own flags and dtypes (`is_c_contiguous`, `is_aligned`, `PyArrayDescr`). Its `as_slice` alone isn't enough, since it also accepts a Fortran-ordered array and the kernels would then read it in the wrong order.
- `float64` input stays `float64` (as does a list of floats), and `float32` stays `float32`. `fft1` returns `complex128` for double input. Integers are refused by the tools that compute (`smooth`, `fft1`, `bandpass`) and kept as they are by the ones that move samples (`window`, `transp`).
- `out=` is a path to write the result to (a store, `.rsf` or `.arrows`), as a tool's output is. Without it the result comes back in memory.
- Errors from the core raise `ValueError` for an input or request the tool refuses, `OSError` for a file or stream that failed, and `MemoryError` when memory runs out. Writing over a file the data is still mapped from (`chain(..., out=)` or `Cube.write`) is refused.
- `gabbro-py/tests/test_bindings.py` checks these (every layout gives the same answer as a C-ordered array), run with `pytest gabbro-py/tests` after installing the wheel.

### Cubes on disk

A cube can live in a Zarr store and be read and written a chunk at a time, through zarr-python, included with `pip install gabbro-rs` on Python 3.12 or newer:

```python
c = gr.Cube.zeros([gr.Axis(1000, 0.004, label="Time"), 600, 5], path="shots.zarr")
c.data[2] = traces          # writes those chunks, through zarr-python's indexing
gr.open("shots.zarr")       # lazy, read only; writable=True opens it r+
np.asarray(c)               # reads the whole store
```

The store is laid out the way `gb` writes one (whole traces per chunk, about 8 MiB, no compressor, the header in the `gabbro` attribute), so `gb` reads it and the other way round. A chunk never written takes no space and reads as the fill value. `cube.replace(...)` leaves the store alone and `cube.save_header()` writes the cube's header back to it.

Tools never load a store-backed cube whole. A `zarr.Array` in a local directory is read by the core itself (zarrs, with the cube's own header, so a `replace`d one is honored), and any other array-like (a remote or in-memory store, h5py, dask) is read a slab of whole traces at a time through its indexing. `Cube.write` streams the same way. A `gb` run writing a store marks its history line ` (unfinished)` until its last row is in, and the reader refuses a store still marked, so a killed run can't be mistaken for one with chunks never written.

Writing over the store a cube reads from (`out=` or `Cube.write` naming it, or a group holding it) is refused, but only when the bindings can see the store: a `zarr.Array` itself. A store wrapped in something else (`dask.array.from_zarr`, an xarray variable's `.data`) reads as any other array-like, so nothing knows where its samples live. Naming that store as the output replaces it before it's read, and the tool gives back fill values without an error. Write to another name, then move it.

## Cross-platform

The only platform-specific questions the core asks are about the standard streams: is stdin or stdout a regular file, which path is behind it, and is it the same file as a given path. These use the `filepath` and `same-file` crates (`/proc/self/fd` on Linux, `F_GETPATH` on macOS, `GetFinalPathNameByHandleW` on Windows). The node's physical memory, for the default memory budget, uses `sysconf` on unix and falls back to an 8 GiB default elsewhere.

An absolute datapath's directory can be given as any path (a relative one is the working directory's), and a header outside the home directory mirrors with its root dropped and a Windows drive as its letter, so `D:\data\x.rsf` puts its binary at `<DIR>/D/data/x.rsf@` (and a share at `unc/<server>/<share>/...`). The `in=` a header records is still a native path, so a header written on Windows points at a Windows path.

`gabbro-cli/tests/roundtrip.rs` runs `gb` itself through those cases: a named output packed by default, absolute datapaths under a named directory and under the user's cache directory, relative datapaths that move with their project and leave behind no directory they made after a failure, a split input on stdin, pipes, each RSF datapath option, `--format` on named outputs and `-`, the same-file refusals, and nothing left behind after a failure. The `rust` workflow (`.github/workflows/rust.yml`) runs it with the unit tests, clippy and the Python wheel's tests on Linux (x86-64 and arm64), macOS arm64 and Windows, on Rust 1.98. It also runs the reference suite against the mixed build on the three that build the C tools, held to the departures listed in `rust/compat/departures.txt`, so a new failure or a departure that quietly starts passing fails the job. The reference suite has not run on Windows, since the C tools don't build there.

## Not done

- `--describe` and the flow engine's integration are not ported, so `gb run` still drives the C tools.
- `smooth` holds the whole array in memory, as the C tool does, and `window` reads a piped input whole (a file input is memory-mapped). `fft1`, `bandpass` and `transp` stream. With box sums, smoothing a slow axis could stream too, holding about 2r planes of it at a time.
- CI builds the wheel only to test it: no wheels are published, and there is no conda or PyPI packaging.

## Lossless Zarr compression

`gb window --compression=fast in.rsf out.zarr` selects a preset for the output.
For a chain, put the option on the chain itself. In Python use
`cube.write("out.zarr", compression="fast")` or pass `compression="fast"`
alongside `out=` to a tool or `gr.chain`. RSF and Arrow reject this option.
Readers select codecs from the Zarr v3 metadata. The chunk grid stays the same.

| Preset | Encoding | Reader requirements |
| --- | --- | --- |
| `none` (default) | Raw bytes | Basic Zarr v3 |
| `portable` | Zstd level 1 | Zstd |
| `fast` | Blosc LZ4 level 3 with bitshuffle | Blosc with LZ4 |
| `compact` | Blosc Zstd level 3 with byte shuffle | Blosc with Zstd |
| `pcodec` | Pcodec level 8 with automatic prediction | Experimental `numcodecs.pcodec` extension |

The Rust CLI and standard Python installation support all five presets.
Pcodec accepts real integer and floating
point samples of at least 16 bits. For complex and 8-bit samples, use one
of the other presets. Python's on-disk allocation helpers such as
`Cube.zeros(path=...)` still create uncompressed arrays.

See the [filesystem benchmark and network estimates](../benchmarks/zarr.md).
