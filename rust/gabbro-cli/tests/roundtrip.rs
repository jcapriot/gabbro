// round trips through the gb binary: where an RSF output's binary goes,
// redirected and piped standard streams, same-file refusals, and cleanup on
// failure. written to run unchanged on linux, macos and windows.
//
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The gabbro authors
// Provenance: original work.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use gabbro_core::io::rsf::{parse, Dict};

const GB: &str = env!("CARGO_BIN_EXE_gb");
const SEP: &[u8] = b"\x0c\x0c\x04";
const N1: usize = 4;
const N2: usize = 3;

/// A fresh, empty directory for one test, inside the target directory.
fn workdir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("roundtrip").join(name);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// The test samples, trace by trace: sample i of trace j is 10 j + i.
fn samples() -> Vec<f32> {
    (0..N2).flat_map(|j| (0..N1).map(move |i| (10 * j + i) as f32)).collect()
}

/// A packed RSF file of `samples()`, n1=4 by n2=3.
fn packed(data: &[f32]) -> Vec<u8> {
    let mut v = format!("n1={N1}\nn2={N2}\nd1=0.004\ndata_format=\"native_float\"\nin=\"stdin\"\n").into_bytes();
    v.extend_from_slice(SEP);
    data.iter().for_each(|x| v.extend_from_slice(&x.to_ne_bytes()));
    v
}

/// gb in `dir`, with a home and cache directories of its own there, and a
/// GB_DATAPATH it must ignore (dp/ stays empty in every test).
fn gb(dir: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(GB);
    c.args(args)
        .current_dir(dir)
        .env("GB_DATAPATH", dir.join("dp"))
        .env("HOME", dir.join("home"))
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .env("LOCALAPPDATA", dir.join("appdata"));
    c
}

/// Where a split binary goes with no directory named, for `gb(dir, ..)`:
/// gabbro/rsf in the system's per-user cache directory.
fn cache_root(dir: &Path) -> PathBuf {
    let cache = if cfg!(windows) {
        dir.join("appdata")
    } else if cfg!(target_os = "macos") {
        dir.join("home").join("Library").join("Caches")
    } else {
        dir.join("cache")
    };
    cache.join("gabbro").join("rsf")
}

fn ok(o: Output) -> Output {
    assert!(o.status.success(), "gb failed: {}", String::from_utf8_lossy(&o.stderr));
    o
}

/// The header part of an RSF file and the binary it points at: the inline
/// bytes for a packed file, else the file named by its last `in=`.
fn read_rsf(path: &Path) -> (String, PathBuf, Vec<f32>) {
    let raw = fs::read(path).unwrap();
    let (hdr, bin_path, bin) = match raw.windows(3).position(|w| w == SEP) {
        Some(k) => (String::from_utf8_lossy(&raw[..k]).into_owned(), PathBuf::from("stdin"), raw[k + 3..].to_vec()),
        None => {
            let hdr = String::from_utf8_lossy(&raw).into_owned();
            // the header grammar (quoting, last value wins) is the core's;
            // a relative in= is relative to the header's own directory
            let mut dict = Dict::new();
            parse(&mut dict, &raw).unwrap();
            let p = path.parent().unwrap().join(dict.get("in").expect("an in= key"));
            let bin = fs::read(&p).unwrap_or_else(|e| panic!("cannot read binary {}: {e}", p.display()));
            (hdr, p, bin)
        }
    };
    let data = bin.as_chunks::<4>().0.iter().map(|&c| f32::from_ne_bytes(c)).collect();
    (hdr, bin_path, data)
}

/// The binary a header names is under the scratch directory `root`, and
/// named by an ordinary path (never Windows' verbatim `\\?\` form, which
/// other programs reading the header can't use).
fn assert_under(bin: &Path, root: &Path) {
    assert!(!bin.to_string_lossy().starts_with(r"\\?\"), "in= is a verbatim path: {}", bin.display());
    let (b, root) = (fs::canonicalize(bin).unwrap(), fs::canonicalize(root).unwrap());
    assert!(b.starts_with(&root), "binary {} is not under {}", b.display(), root.display());
}

fn transposed(d: &[f32]) -> Vec<f32> {
    (0..N1).flat_map(|i| (0..N2).map(move |j| d[j * N1 + i])).collect()
}

/// Every file left under a directory, recursively.
fn files_under(d: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(d) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() { out.extend(files_under(&p)) } else { out.push(p) }
        }
    }
    out
}

#[test]
fn a_named_output_is_packed_whatever_gb_datapath_says() {
    let dir = workdir("named");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    ok(gb(&dir, &["window", "--n=1=2", "in.rsf", "out.rsf"]).output().unwrap());

    let (hdr, bin, data) = read_rsf(&dir.join("out.rsf"));
    assert_eq!(bin, Path::new("stdin"), "a named output should be packed:\n{hdr}");
    let want: Vec<f32> = samples().chunks(N1).flat_map(|t| t[..2].to_vec()).collect();
    assert_eq!(data, want);
    assert!(files_under(&dir.join("dp")).is_empty(), "GB_DATAPATH is not read");
    assert!(files_under(&cache_root(&dir)).is_empty());
}

#[test]
fn rsf_datapath_splits_under_the_directory_it_names() {
    let dir = workdir("named_root");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    // a relative directory is the working directory's, made if missing
    ok(gb(&dir, &["window", "--n=1=2", "--rsf-absdatapath=scratch", "in.rsf", "out.rsf"]).output().unwrap());

    let (_, bin, data) = read_rsf(&dir.join("out.rsf"));
    assert_under(&bin, &dir.join("scratch"));
    assert!(bin.to_string_lossy().ends_with("out.rsf@"));
    let want: Vec<f32> = samples().chunks(N1).flat_map(|t| t[..2].to_vec()).collect();
    assert_eq!(data, want);
    assert!(files_under(&dir.join("dp")).is_empty());
}

#[test]
fn datapath_alone_splits_under_the_user_cache_directory() {
    let dir = workdir("cache_root");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    ok(gb(&dir, &["transp", "--rsf-absdatapath", "in.rsf", "out.rsf"]).output().unwrap());

    let (_, bin, data) = read_rsf(&dir.join("out.rsf"));
    assert_under(&bin, &cache_root(&dir));
    assert_eq!(data, transposed(&samples()));
    assert!(files_under(&dir.join("dp")).is_empty());
}

#[test]
fn redirected_stdout_splits_under_the_directory_named() {
    let dir = workdir("redirect");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    let out = File::create(dir.join("out.rsf")).unwrap();
    ok(gb(&dir, &["transp", "--format=rsf", "--rsf-absdatapath=scratch", "in.rsf"]).stdout(out).output().unwrap());

    let (_, bin, data) = read_rsf(&dir.join("out.rsf"));
    assert_under(&bin, &dir.join("scratch"));
    assert_eq!(data, transposed(&samples()));

    // the name stdout happens to point at doesn't pick the format
    let out = File::create(dir.join("guess.rsf")).unwrap();
    ok(gb(&dir, &["transp", "in.rsf"]).stdout(out).output().unwrap());
    assert_eq!(&fs::read(dir.join("guess.rsf")).unwrap()[..4], &[0xff; 4]);
}

#[test]
fn redirected_stdin_reads_a_split_input() {
    // a split input on stdin: its relative in= resolves against the file
    // behind stdin, not the working directory
    let dir = workdir("stdin");
    fs::create_dir_all(dir.join("sub")).unwrap();
    let mut hdr = format!("n1={N1}\nn2={N2}\ndata_format=\"native_float\"\nin=\"in.rsf@\"\n").into_bytes();
    hdr.push(b'\n');
    fs::write(dir.join("sub").join("in.rsf"), hdr).unwrap();
    let bin: Vec<u8> = samples().iter().flat_map(|x| x.to_ne_bytes()).collect();
    fs::write(dir.join("sub").join("in.rsf@"), bin).unwrap();

    let inp = File::open(dir.join("sub").join("in.rsf")).unwrap();
    let o = ok(gb(&dir, &["transp", "--format=rsf"]).stdin(inp).output().unwrap());
    fs::write(dir.join("out.rsf"), o.stdout).unwrap();
    assert_eq!(read_rsf(&dir.join("out.rsf")).2, transposed(&samples()));
}

#[test]
fn an_rsf_pipe_is_packed() {
    let dir = workdir("pipe");
    let mut child = gb(&dir, &["transp", "--format=rsf"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(&packed(&samples())).unwrap();
    let o = ok(child.wait_with_output().unwrap());
    fs::write(dir.join("out.rsf"), &o.stdout).unwrap();
    let (hdr, bin, data) = read_rsf(&dir.join("out.rsf"));
    assert_eq!(bin, Path::new("stdin"), "a pipe should get a packed file:\n{hdr}");
    assert_eq!(data, transposed(&samples()));
    assert!(files_under(&dir.join("dp")).is_empty());
}

#[test]
fn packed_and_beside() {
    let dir = workdir("layouts");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    ok(gb(&dir, &["transp", "in.rsf", "a.rsf"]).output().unwrap());
    ok(gb(&dir, &["transp", "--rsf-reldatapath", "a.rsf", "b.rsf"]).output().unwrap());
    let (_, bin_a, a) = read_rsf(&dir.join("a.rsf"));
    assert_eq!(bin_a, Path::new("stdin"));
    assert_eq!(a, transposed(&samples()));
    // twice transposed is the input again, and the binary sits beside
    let (_, _, b) = read_rsf(&dir.join("b.rsf"));
    assert!(dir.join("b.rsf@").is_file());
    assert_eq!(b, samples());
}

#[test]
fn refuses_to_overwrite_its_input() {
    let dir = workdir("same");
    let bytes = packed(&samples());
    fs::write(dir.join("in.rsf"), &bytes).unwrap();

    let o = gb(&dir, &["transp", "in.rsf", "-o", "in.rsf"]).output().unwrap();
    assert!(!o.status.success());
    // the same file reached through stdin
    let inp = File::open(dir.join("in.rsf")).unwrap();
    let o = gb(&dir, &["transp", "-o", "in.rsf"]).stdin(inp).output().unwrap();
    assert!(!o.status.success());
    assert_eq!(fs::read(dir.join("in.rsf")).unwrap(), bytes);
}

#[test]
fn failure_leaves_nothing_behind() {
    // the header promises three traces and the pipe holds two
    let dir = workdir("fail");
    let mut short = packed(&samples());
    short.truncate(short.len() - N1 * 4);
    let mut child =
        gb(&dir, &["fft1", "--rsf-absdatapath", "-o", "out.rsf"]).stdin(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(&short).unwrap();
    let o = child.wait_with_output().unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("ended early"), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!dir.join("out.rsf").exists());
    let root = cache_root(&dir);
    assert!(files_under(&root).is_empty(), "left behind: {:?}", files_under(&root));
}

#[test]
fn smooth_and_bandpass_round_trip_through_files() {
    // the float tools through split files: smoothing a constant keeps it,
    // and a bandpass of zeros stays zero
    let dir = workdir("float");
    let c = vec![2.5f32; N1 * N2];
    fs::write(dir.join("c.rsf"), packed(&c)).unwrap();
    ok(gb(&dir, &["smooth", "--rect=1=3", "--rect=2=2", "c.rsf", "s.rsf"]).output().unwrap());
    for (x, y) in read_rsf(&dir.join("s.rsf")).2.iter().zip(&c) {
        assert!((x - y).abs() < 1e-6, "{x} != {y}");
    }
    fs::write(dir.join("z.rsf"), packed(&[0.0; N1 * N2])).unwrap();
    ok(gb(&dir, &["bandpass", "--flo=5", "--fhi=60", "z.rsf", "b.rsf"]).output().unwrap());
    assert!(read_rsf(&dir.join("b.rsf")).2.iter().all(|&x| x == 0.0));
}

#[test]
fn whole_cube_budget_is_refused_before_any_output() {
    // a transp in a chain needs the cube twice; with --mem far below that,
    // the refusal comes first and an existing output is left as it was
    let dir = workdir("budget");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    fs::write(dir.join("out.rsf"), b"keep me").unwrap();
    let o = gb(&dir, &["chain", "in.rsf", "out.rsf", "--mem=1e-9", "--", "window", "--n=1=3", ":", "transp"])
        .output()
        .unwrap();
    assert!(!o.status.success());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("transp: needs the whole cube") && err.contains("--mem"), "{err}");
    assert_eq!(fs::read(dir.join("out.rsf")).unwrap(), b"keep me");
    // a single tool's message speaks of the tool, not a chain
    let o = gb(&dir, &["smooth", "--rect=2=2", "--mem=1e-9", "in.rsf", "s.rsf"]).output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success() && !err.contains("chain") && err.contains("--mem"), "{err}");
    assert!(!dir.join("s.rsf").exists());
    // and enough --mem lets both run
    ok(gb(&dir, &["smooth", "--rect=2=2", "--mem=1", "in.rsf", "s.rsf"]).output().unwrap());
}

#[test]
fn an_empty_axis_1_gives_an_empty_output() {
    let dir = workdir("empty1");
    let mut v = b"n1=0\nn2=5\ndata_format=\"native_float\"\nin=\"stdin\"\n".to_vec();
    v.extend_from_slice(SEP);
    fs::write(dir.join("e.rsf"), v).unwrap();
    ok(gb(&dir, &["window", "e.rsf", "w.rsf"]).output().unwrap());
    let (hdr, _, data) = read_rsf(&dir.join("w.rsf"));
    assert!(data.is_empty() && hdr.contains("n1=0"), "{hdr}");
}

#[test]
fn transp_drops_stray_axis_keys_and_swaps_in_a_unit_axis() {
    // d3=, o3= and label3= with no n3=: keys of no axis, which a reader drops
    let dir = workdir("stray");
    let mut v = format!("n1={N1}\nn2={N2}\nd3=0.5\no3=7\nlabel3=\"depth\"\ndata_format=\"native_float\"\nin=\"stdin\"\n").into_bytes();
    v.extend_from_slice(SEP);
    samples().iter().for_each(|x| v.extend_from_slice(&x.to_ne_bytes()));
    fs::write(dir.join("s.rsf"), v).unwrap();
    ok(gb(&dir, &["transp", "--plane=13", "s.rsf", "a.rsf"]).output().unwrap());
    ok(gb(&dir, &["chain", "s.rsf", "b.rsf", "--", "transp", "--plane=13"]).output().unwrap());
    let keys = |p: &str| {
        let (hdr, _, data) = read_rsf(&dir.join(p));
        let mut k: Vec<String> = hdr.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).map(String::from).collect();
        k.sort();
        (k, data)
    };
    let (a, b) = (keys("a.rsf"), keys("b.rsf"));
    assert!(a.0.iter().any(|l| l == "d1=1") && !a.0.iter().any(|l| l.starts_with("label1=")), "{:?}", a.0);
    assert_eq!(a, b);
}

#[test]
fn refuses_an_output_whose_binary_is_the_input() {
    // the input's binary sits beside it as y.rsf@; writing y.rsf beside
    // would truncate the binary still being read
    let dir = workdir("samebin");
    let bin: Vec<u8> = samples().iter().flat_map(|x| x.to_ne_bytes()).collect();
    fs::write(dir.join("y.rsf@"), &bin).unwrap();
    fs::write(dir.join("x.rsf"), format!("n1={N1}\nn2={N2}\ndata_format=\"native_float\"\nin=\"y.rsf@\"\n")).unwrap();
    let o = gb(&dir, &["window", "--rsf-reldatapath", "x.rsf", "y.rsf"]).output().unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("also an input"));
    assert_eq!(fs::read(dir.join("y.rsf@")).unwrap(), bin);
}

#[test]
fn chain_refuses_its_own_options_on_a_step() {
    let dir = workdir("chainopts");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    // --mem on smooth, which has one as a tool; the others on window
    for step in [&["window", "--n=1=3", "--rsf-reldatapath"][..], &["window", "--format=rsf"], &["window", "-v"], &["smooth", "--rect=1=2", "--mem=2"]] {
        let opt = step[step.len() - 1];
        let mut words = vec!["chain", "in.rsf", "out.rsf", "--"];
        words.extend(step);
        let o = gb(&dir, &words).output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && err.contains("is the chain's"), "{opt}: {err}");
        assert!(!dir.join("out.rsf").exists());
    }
}

#[test]
fn chain_history_is_the_pipes() {
    // the same history lines as the tools piped together: the first step
    // reading the file, the rest reading a pipe
    let dir = workdir("history");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    let gbp = |args: &str| format!("{GB} {args}");
    let pipe = format!("{} | {} | {} > piped.rsf", gbp("window --n=1=3 in.rsf"), gbp("smooth --rect=1=2"), gbp("transp --format=rsf"));
    let shell = if cfg!(windows) { ("cmd", "/C") } else { ("sh", "-c") };
    let o = Command::new(shell.0).arg(shell.1).arg(&pipe).current_dir(&dir).env("GB_DATAPATH", dir.join("dp")).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    ok(gb(&dir, &["chain", "in.rsf", "chained.rsf", "--", "window", "--n=1=3", ":", "smooth", "--rect=1=2", ":", "transp"])
        .output()
        .unwrap());
    let history = |p: &str| -> Vec<String> {
        read_rsf(&dir.join(p)).0.lines().filter(|l| l.starts_with("# ")).map(String::from).collect()
    };
    assert_eq!(history("piped.rsf"), history("chained.rsf"));
}

/// A store's samples, read back through gb as a packed RSF file.
fn store_samples(dir: &Path, store: &str) -> Vec<f32> {
    ok(gb(dir, &["window", store, "back.rsf"]).output().unwrap());
    read_rsf(&dir.join("back.rsf")).2
}

#[test]
fn a_store_round_trips_the_samples_and_header() {
    let dir = workdir("store");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    ok(gb(&dir, &["window", "in.rsf", "out.zarr"]).output().unwrap());
    assert!(dir.join("out.zarr").join("zarr.json").is_file());
    assert!(files_under(&dir.join("dp")).is_empty(), "a store needs no binary under GB_DATAPATH");
    assert_eq!(store_samples(&dir, "out.zarr"), samples());
    let (hdr, _, _) = read_rsf(&dir.join("back.rsf"));
    assert!(hdr.contains("d1=0.004"), "{hdr}");
    assert!(hdr.contains("< out.zarr"), "the history names the store: {hdr}");
}

#[test]
fn lossless_presets_round_trip_and_require_a_store() {
    let dir = workdir("compression");
    let mut values = samples();
    values[..5].copy_from_slice(&[-0.0, f32::from_bits(1), f32::from_bits(0x7fc12345), f32::INFINITY, f32::NEG_INFINITY]);
    fs::write(dir.join("in.rsf"), packed(&values)).unwrap();
    for preset in ["none", "portable", "fast", "compact", "pcodec"] {
        let option = format!("--compression={preset}");
        ok(gb(&dir, &["window", &option, "in.rsf", "out.zarr"]).output().unwrap());
        let got = store_samples(&dir, "out.zarr");
        assert!(got.iter().map(|v| v.to_bits()).eq(values.iter().map(|v| v.to_bits())), "{preset}");
    }
    for (preset, path) in [("fast", "x.rsf"), ("compact", "x.arrows"), ("bogus", "x.zarr")] {
        let out = gb(&dir, &["window", &format!("--compression={preset}"), "in.rsf", path]).output().unwrap();
        assert!(!out.status.success() && !dir.join(path).exists());
    }
}

#[test]
fn a_store_of_zeros_keeps_every_chunk() {
    // zarr leaves out a chunk of fill values by default (it reads back the
    // same), but a store gb writes has every chunk on disk
    let dir = workdir("store_zeros");
    fs::write(dir.join("in.rsf"), packed(&[0.0; N1 * N2])).unwrap();
    ok(gb(&dir, &["window", "in.rsf", "z.zarr"]).output().unwrap());
    assert_eq!(store_samples(&dir, "z.zarr"), vec![0.0; N1 * N2]);
}

#[test]
fn a_store_missing_a_chunk_reads_the_fill_value() {
    // zarr's own rule: a chunk never written holds the fill value (zarr-python
    // leaves out chunks of fill values, and a store made empty is filled later)
    let dir = workdir("store_missing");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    ok(gb(&dir, &["window", "in.rsf", "s.zarr"]).output().unwrap());
    // n1=4 by n2=3 is one chunk, so every sample was in the one removed
    let chunks = files_under(&dir.join("s.zarr").join("c"));
    assert_eq!(chunks.len(), 1);
    fs::remove_file(&chunks[0]).unwrap();
    ok(gb(&dir, &["window", "s.zarr", "t.rsf"]).output().unwrap());
    assert_eq!(read_rsf(&dir.join("t.rsf")).2, vec![0.0; N1 * N2]);
}

#[test]
fn a_store_takes_no_layout_and_never_replaces_other_data() {
    let dir = workdir("store_refusals");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    let o = gb(&dir, &["window", "--rsf-reldatapath", "in.rsf", "p.zarr"]).output().unwrap();
    assert!(!o.status.success() && !dir.join("p.zarr").exists());
    fs::create_dir_all(dir.join("mine")).unwrap();
    fs::write(dir.join("mine").join("keep.txt"), b"keep").unwrap();
    let o = gb(&dir, &["window", "in.rsf", "mine"]).output().unwrap();
    assert!(!o.status.success());
    assert_eq!(fs::read(dir.join("mine").join("keep.txt")).unwrap(), b"keep");
}

#[test]
fn transp_and_chain_read_and_write_stores() {
    let dir = workdir("store_tools");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    ok(gb(&dir, &["window", "in.rsf", "in.zarr"]).output().unwrap());
    ok(gb(&dir, &["transp", "in.zarr", "t.zarr"]).output().unwrap());
    assert_eq!(store_samples(&dir, "t.zarr"), transposed(&samples()));
    ok(gb(&dir, &["chain", "in.zarr", "c.zarr", "--", "transp", ":", "transp"]).output().unwrap());
    assert_eq!(store_samples(&dir, "c.zarr"), samples());
}

/// Run `gb args` with `input` on stdin; its stdout.
fn piped(dir: &Path, args: &[&str], input: &[u8]) -> Vec<u8> {
    let mut child = gb(dir, args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let input = input.to_vec();
    let feed = std::thread::spawn(move || stdin.write_all(&input));
    let o = ok(child.wait_with_output().unwrap());
    feed.join().unwrap().unwrap();
    o.stdout
}

#[test]
fn a_pipe_is_an_arrow_stream_read_back_by_gb() {
    let dir = workdir("arrow_pipe");
    let stream = piped(&dir, &["transp"], &packed(&samples()));
    assert_eq!(&stream[..4], &[0xff; 4], "an arrow stream starts with its continuation marker");
    assert!(files_under(&dir.join("dp")).is_empty(), "a stream needs no binary under GB_DATAPATH");
    // gb reads the stream on stdin and writes RSF when asked
    let back = piped(&dir, &["transp", "--format=rsf"], &stream);
    fs::write(dir.join("back.rsf"), back).unwrap();
    assert_eq!(read_rsf(&dir.join("back.rsf")).2, samples());
}

#[test]
fn arrows_files_named_or_redirected_are_the_same_stream() {
    let dir = workdir("arrow_files");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    ok(gb(&dir, &["window", "in.rsf", "named.arrows"]).output().unwrap());
    let out = File::create(dir.join("redirected.arrows")).unwrap();
    ok(gb(&dir, &["window", "in.rsf"]).stdout(out).output().unwrap());
    assert_eq!(fs::read(dir.join("named.arrows")).unwrap(), fs::read(dir.join("redirected.arrows")).unwrap());
    ok(gb(&dir, &["window", "named.arrows", "back.rsf"]).output().unwrap());
    assert_eq!(read_rsf(&dir.join("back.rsf")).2, samples());
    // a stream has no layouts
    assert!(!gb(&dir, &["window", "--rsf-reldatapath", "in.rsf", "p.arrows"]).output().unwrap().status.success());
    assert!(!dir.join("p.arrows").exists());
}

#[test]
fn a_pipe_cut_before_its_end_marker_fails_downstream() {
    // every sample sent, then the tool died: a shell without pipefail
    // drops its status, so the next tool has to notice
    let dir = workdir("arrow_cut");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    ok(gb(&dir, &["window", "in.rsf", "a.arrows"]).output().unwrap());
    let mut a = fs::read(dir.join("a.arrows")).unwrap();
    a.truncate(a.len() - 8);
    fs::write(dir.join("cut.arrows"), &a).unwrap();
    let o = gb(&dir, &["window", "--format=rsf"]).stdin(File::open(dir.join("cut.arrows")).unwrap()).output().unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("end marker"), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn a_dash_output_takes_the_format_it_is_given() {
    let dir = workdir("dash_format");
    let input = packed(&samples());
    // rsf on a pipe, packed since a pipe has no name
    let rsf = piped(&dir, &["transp", "-", "-", "--format=rsf"], &input);
    fs::write(dir.join("rsf.rsf"), &rsf).unwrap();
    let (hdr, bin, data) = read_rsf(&dir.join("rsf.rsf"));
    assert_eq!(bin, Path::new("stdin"), "a pipe should get a packed file:\n{hdr}");
    assert_eq!(data, transposed(&samples()));
    // arrow, also given outright, and through -o
    let arrow = piped(&dir, &["transp", "-o", "-", "--format=arrow"], &input);
    assert_eq!(&arrow[..4], &[0xff; 4]);
    // a store is a directory, which stdout can't be
    let o = gb(&dir, &["transp", "-", "-", "--format=zarr"]).stdin(File::open(dir.join("rsf.rsf")).unwrap()).output().unwrap();
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("standard output"), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn format_beats_the_name_and_the_redirect() {
    let dir = workdir("format_wins");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    // a name with no extension would be a store
    ok(gb(&dir, &["window", "--format=rsf", "in.rsf", "plain"]).output().unwrap());
    assert!(dir.join("plain").is_file());
    assert_eq!(read_rsf(&dir.join("plain")).2, samples());
    ok(gb(&dir, &["window", "--format=arrow", "in.rsf", "s.out"]).output().unwrap());
    assert_eq!(&fs::read(dir.join("s.out")).unwrap()[..4], &[0xff; 4]);
    ok(gb(&dir, &["window", "--format=zarr", "in.rsf", "z.rsf"]).output().unwrap());
    assert!(dir.join("z.rsf").join("zarr.json").is_file());
    // stdout redirected onto a .rsf file is written as arrow when asked
    let out = File::create(dir.join("r.rsf")).unwrap();
    ok(gb(&dir, &["window", "--format=arrow", "in.rsf"]).stdout(out).output().unwrap());
    assert_eq!(&fs::read(dir.join("r.rsf")).unwrap()[..4], &[0xff; 4]);
}

#[test]
fn rsf_datapaths_are_only_for_rsf_and_named_outputs() {
    let dir = workdir("rsf_datapaths");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    // with a named rsf output they pick where the samples go
    ok(gb(&dir, &["window", "--format=rsf", "--rsf-reldatapath", "in.rsf", "b"]).output().unwrap());
    assert!(dir.join("b@").is_file());
    // with another format they are refused, before anything is written
    for (fmt, name) in [("zarr", "z.zarr"), ("arrow", "a.arrows")] {
        let o = gb(&dir, &["window", &format!("--format={fmt}"), "--rsf-reldatapath", "in.rsf", name]).output().unwrap();
        assert!(!o.status.success(), "--format {fmt} with --rsf-reldatapath should be refused");
        assert!(!dir.join(name).exists());
    }
    // the old flags are gone
    for old in [&["--pack"][..], &["--rsf-binary", "beside"], &["--rsf-datapath", "s"]] {
        let o = gb(&dir, &[&["window"][..], old, &["in.rsf", "old.rsf"]].concat()).output().unwrap();
        assert!(!o.status.success(), "{old:?} should be refused");
    }
    // both at once put the binary in two places
    let o = gb(&dir, &["window", "--rsf-reldatapath", "--rsf-absdatapath=s", "in.rsf", "c.rsf"]).output().unwrap();
    assert!(!o.status.success(), "--rsf-reldatapath with --rsf-absdatapath should be refused");
    assert!(!dir.join("c.rsf").exists());
    // on a pipe either is refused: a pipe has no name to place a binary by
    for flag in ["--rsf-reldatapath", "--rsf-absdatapath"] {
        let o = gb(&dir, &["transp", "--format=rsf", flag])
            .stdin(File::open(dir.join("in.rsf")).unwrap())
            .stdout(Stdio::piped())
            .output()
            .unwrap();
        assert!(!o.status.success(), "{flag} on a pipe should be refused");
        assert!(String::from_utf8_lossy(&o.stderr).contains("a pipe has no name"), "{}", String::from_utf8_lossy(&o.stderr));
    }
}

#[test]
fn a_relative_datapath_moves_with_its_header() {
    let dir = workdir("reldatapath");
    fs::create_dir_all(dir.join("proj")).unwrap();
    fs::write(dir.join("proj").join("in.rsf"), packed(&samples())).unwrap();
    ok(gb(&dir.join("proj"), &["transp", "--rsf-reldatapath=bin/sub", "in.rsf", "out.rsf"]).output().unwrap());
    let hdr = fs::read_to_string(dir.join("proj").join("out.rsf")).unwrap();
    let want = Path::new("bin").join("sub").join("out.rsf@");
    assert!(hdr.contains(&format!("in=\"{}\"", want.display())), "in= should be relative:\n{hdr}");
    // the whole project moved: the header still finds its samples
    fs::rename(dir.join("proj"), dir.join("moved")).unwrap();
    assert_eq!(read_rsf(&dir.join("moved").join("out.rsf")).2, transposed(&samples()));
    // a sibling directory is still relative
    ok(gb(&dir.join("moved"), &["transp", "--rsf-reldatapath=../bins", "in.rsf", "up.rsf"]).output().unwrap());
    assert!(dir.join("bins").join("up.rsf@").is_file());
    assert_eq!(read_rsf(&dir.join("moved").join("up.rsf")).2, transposed(&samples()));
    assert!(files_under(&dir.join("dp")).is_empty() && files_under(&cache_root(&dir)).is_empty());
}

#[test]
fn a_d_or_o_that_is_not_a_number_reads_as_its_default_and_says_so() {
    let dir = workdir("not_a_number");
    let bin: Vec<u8> = (0..8).flat_map(|k| (k as f32).to_ne_bytes()).collect();
    fs::write(dir.join("x.bin"), &bin).unwrap();
    for (key, tok, dflt) in [("d1", "0,004", "1"), ("o1", "4e-3s", "0")] {
        let other = if key == "d1" { "o1=2" } else { "d1=0.5" };
        let fmt = "esize=4 data_format=\"native_float\" in=\"x.bin\"";
        fs::write(dir.join("in.rsf"), format!("n1=8 {key}={tok} {other} {fmt}\n")).unwrap();
        let o = ok(gb(&dir, &["window", "--n=1=4", "in.rsf", "out.rsf"]).output().unwrap());
        let err = String::from_utf8_lossy(&o.stderr).to_string();
        let said = format!("window: note: 'in.rsf' has {key}={tok}, which is not a number, so it reads as the default, {key}={dflt};");
        assert_eq!(err.lines().count(), 1, "{err}");
        assert!(err.starts_with(&said), "{err}");
        // in a chain, the step that read it says it
        let o = ok(gb(&dir, &["chain", "in.rsf", "c.rsf", "--", "smooth", "--rect=1=2", ":", "window", "--n=1=4"]).output().unwrap());
        let err = String::from_utf8_lossy(&o.stderr).to_string();
        assert!(err.starts_with(&said.replace("window:", "smooth:")) && err.lines().count() == 1, "{err}");
        let hdr = String::from_utf8_lossy(&fs::read(dir.join("out.rsf")).unwrap()).to_string();
        assert!(hdr.contains(&format!("{key}={dflt}")) && hdr.contains(other), "{hdr}");
        // what was written holds the default, so the next tool says nothing
        let o = ok(gb(&dir, &["window", "--n=1=2", "out.rsf", "out2.rsf"]).output().unwrap());
        assert!(o.stderr.is_empty(), "{}", String::from_utf8_lossy(&o.stderr));
    }
}

#[test]
fn a_file_too_many_is_named_and_refused() {
    let dir = workdir("too_many");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    let named = "the output is named by --out (or -o), so every file is an input, and one input is read";
    for (args, extra, why) in [
        (&["window", "in.rsf", "--out=o.rsf", "b.rsf"][..], "b.rsf", named),
        (&["window", "in.rsf", "b.rsf", "-o", "o.rsf"], "b.rsf", named),
        (&["window", "in.rsf", "b.rsf", "o.rsf"], "o.rsf", "one input is read and one output written"),
    ] {
        let o = gb(&dir, args).output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && !dir.join("o.rsf").exists() && !dir.join("b.rsf").exists());
        assert!(err.contains(&format!("'{extra}' is one file too many: {why}")), "{err}");
    }
}

#[test]
fn an_option_takes_its_value_after_an_equals_sign() {
    let dir = workdir("equals");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    // as the next word the value is refused, on a tool and on a chain's step
    for args in [&["window", "--n", "1=2", "in.rsf", "o.rsf"][..], &["chain", "in.rsf", "o.rsf", "--", "smooth", "--rect", "1=2"]] {
        let o = gb(&dir, args).output().unwrap();
        assert!(!o.status.success(), "{args:?}");
        assert!(String::from_utf8_lossy(&o.stderr).contains("equal sign"), "{}", String::from_utf8_lossy(&o.stderr));
        assert!(!dir.join("o.rsf").exists());
    }
    ok(gb(&dir, &["window", "--n=1=2", "--format=rsf", "in.rsf", "o.rsf"]).output().unwrap());
    // -o is the short one, and takes its file either way
    for o in [&["-o", "p.rsf"][..], &["-o=q.rsf"]] {
        let args: Vec<&str> = ["window", "--n=1=2", "in.rsf"].iter().chain(o).copied().collect();
        ok(gb(&dir, &args).output().unwrap());
    }
    assert!(dir.join("p.rsf").exists() && dir.join("q.rsf").exists());
    assert!(!gb(&dir, &["window", "-o", "p.rsf", "--out=q.rsf", "in.rsf"]).output().unwrap().status.success());
}

#[test]
fn a_relative_datapath_refuses_an_absolute_directory() {
    let dir = workdir("reldatapath_abs");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    let abs = dir.join("elsewhere");
    let o = gb(&dir, &["window", &format!("--rsf-reldatapath={}", abs.display()), "in.rsf", "o.rsf"]).output().unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("absolute"), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!dir.join("o.rsf").exists() && !abs.exists());
}

#[test]
fn a_failed_relative_datapath_removes_only_the_directories_it_made() {
    // the header promises three traces and the pipe holds two
    let dir = workdir("reldatapath_fail");
    fs::create_dir_all(dir.join("kept")).unwrap();
    let mut short = packed(&samples());
    short.truncate(short.len() - N1 * 4);
    let mut child = gb(&dir, &["fft1", "--rsf-reldatapath=kept/new/deeper", "-o", "out.rsf"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&short).unwrap();
    assert!(!child.wait_with_output().unwrap().status.success());
    assert!(!dir.join("out.rsf").exists());
    assert!(!dir.join("kept").join("new").exists(), "the directories it made should be gone");
    assert!(dir.join("kept").is_dir(), "a directory that was there stays");
}

#[test]
fn the_environment_does_not_pick_a_pipes_format() {
    // GB_STREAM is gone: a pipe is an arrow stream unless the command says
    let dir = workdir("no_gb_stream");
    let mut child = gb(&dir, &["transp"]).env("GB_STREAM", "rsf").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(&packed(&samples())).unwrap();
    let o = ok(child.wait_with_output().unwrap());
    assert_eq!(&o.stdout[..4], &[0xff; 4]);
}

/// A python to run the compat shim with, if there is one.
fn python() -> Option<&'static str> {
    ["python3", "python"].into_iter().find(|p| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success()))
}

#[test]
fn the_compat_shim_writes_rsf_whatever_the_name() {
    // the C tools write RSF to any name and any pipe, so the shim in front
    // of the rust gb has to as well
    let Some(py) = python() else {
        eprintln!("no python, skipping the compat shim");
        return;
    };
    let shim = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("compat").join("gb");
    let dir = workdir("compat_rsf");
    fs::write(dir.join("in.rsf"), packed(&samples())).unwrap();
    let shim_cmd = |args: &[&str]| {
        let mut c = Command::new(py);
        c.arg(&shim).args(args).current_dir(&dir).env("GB_RUST", GB).env("GB_DATAPATH", dir.join("dp"));
        c
    };
    // the C rule, made by the shim: a named output splits under GB_DATAPATH
    ok(shim_cmd(&["window", "in.rsf", "split.rsf"]).output().unwrap());
    let (_, bin, data) = read_rsf(&dir.join("split.rsf"));
    assert_under(&bin, &dir.join("dp"));
    assert_eq!(data, samples());
    ok(shim_cmd(&["window", "in.rsf", "out=plain", "pack=y"]).output().unwrap());
    assert!(dir.join("plain").is_file(), "out=plain should be an RSF file, not a store");
    assert_eq!(read_rsf(&dir.join("plain")).2, samples());
    let o = ok(shim_cmd(&["transp"]).stdin(File::open(dir.join("in.rsf")).unwrap()).stdout(Stdio::piped()).output().unwrap());
    fs::write(dir.join("piped.rsf"), &o.stdout).unwrap();
    assert_eq!(read_rsf(&dir.join("piped.rsf")).2, transposed(&samples()));
}
