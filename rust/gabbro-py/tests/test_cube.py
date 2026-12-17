# the cube api against the gb tools: the same file through gb and through gabbro_rs gives the same axes, keys and samples.
#
# Written by Joseph Capriotti, Terra AI,
# December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import gabbro_rs as gr
from gabbro_rs import Axis, Cube

GB = os.environ.get(
    "GB_RUST", str(Path(__file__).resolve().parents[2] / "target" / "release" / ("gb.exe" if os.name == "nt" else "gb"))
)
pytestmark = pytest.mark.skipif(not Path(GB).is_file(), reason=f"no gb binary at {GB} (cargo build --release)")

AXES = (Axis(500, 0.004, 0.1, "Time", "s"), Axis(40, 25.0, 100.0, "Offset", "m"), Axis(3, 1.0, 1.0, "Shot", None))


@pytest.fixture
def work(tmp_path, monkeypatch):
    # GB_DATAPATH is not read (dp/ stays empty), and the cache directories
    # a split binary defaults to are the test's own
    monkeypatch.setenv("GB_DATAPATH", str(tmp_path / "dp"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1)
    c = Cube(rng.standard_normal((3, 40, 500)).astype("f4"), AXES, {"survey": "test"}, ["# made by the test"])
    c.write("in.rsf")
    return tmp_path


def gb(*args):
    subprocess.run([GB, *args], check=True, capture_output=True)


def as_read(keys):
    """Free keys as an RSF reader gives them back: text, and a number as
    the token gb writes for it."""
    return {k: v if isinstance(v, str) else str(v if isinstance(v, int) or v != int(v) else int(v)) for k, v in keys.items()}


def same(cube, path):
    """`cube` holds what gb wrote to `path`: axes, free keys, samples."""
    ref = gr.open(path)
    assert cube.axes == ref.axes
    assert as_read(cube.keys) == ref.keys
    want = np.asarray(ref.data)
    got = cube.data.astype(want.dtype) if cube.dtype == np.complex128 else cube.data
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


def test_open_reads_what_was_written(work):
    c = gr.open("in.rsf")
    assert c.axes == AXES and c.keys == {"survey": "test"}
    assert c.history[0] == "# made by the test"
    assert isinstance(c.data, np.memmap) and not c.data.flags.writeable
    # packed, as a gb tool writes it, and GB_DATAPATH not read
    assert b"in=\"stdin\"" in (work / "in.rsf").read_bytes()[:4096]
    assert not (work / "dp").exists()


def cache_root(tmp):
    """gabbro/rsf in the user's cache directory, as the work fixture sets it."""
    if os.name == "nt":
        cache = tmp / "appdata"
    elif sys.platform == "darwin":
        cache = tmp / "home" / "Library" / "Caches"
    else:
        cache = tmp / "cache"
    return cache / "gabbro" / "rsf"


def binary_of(path):
    """the last in= of a split header, as a path"""
    return Path(re.findall(r'in="([^"]*)"', Path(path).read_text())[-1])


def test_write_puts_the_binary_where_asked(work):
    c = gr.open("in.rsf")
    c.write("cached.rsf", absdatapath=True)
    assert binary_of("cached.rsf").is_absolute()
    assert binary_of("cached.rsf").resolve().is_relative_to(cache_root(work).resolve())
    c.write("named.rsf", absdatapath="scratch")
    assert binary_of("named.rsf").resolve().is_relative_to((work / "scratch").resolve())
    c.write("next.rsf", reldatapath=True)
    assert binary_of("next.rsf") == Path("next.rsf@") and (work / "next.rsf@").is_file()
    c.write("sub.rsf", reldatapath=Path("bin"))
    assert binary_of("sub.rsf") == Path("bin") / "sub.rsf@"
    for name in ("cached.rsf", "named.rsf", "next.rsf", "sub.rsf"):
        np.testing.assert_array_equal(gr.open(name).data, c.data)
    assert not (work / "dp").exists()


def test_write_refuses_a_layout_it_cannot_follow(work):
    c = gr.open("in.rsf")
    with pytest.raises(ValueError, match="give one"):
        c.write("x.rsf", reldatapath=True, absdatapath="scratch")
    with pytest.raises(TypeError, match="a directory"):
        c.write("x.rsf", absdatapath=3)
    with pytest.raises(ValueError, match="absolute"):
        c.write("x.rsf", reldatapath=str(work / "elsewhere"))
    assert not (work / "x.rsf").exists()


def test_fft1_matches_gb(work):
    gb("fft1", "in.rsf", "ref.rsf")
    spec = gr.fft1(gr.open("in.rsf"))
    same(spec, "ref.rsf")
    assert spec.axes[0].label == "Frequency" and spec.axes[0].unit == "Hz"
    assert spec.keys["fft1_n"] == 500


def test_fft1_opt_matches_gb(work):
    gb("fft1", "--n1=510", "--opt", "in.rsf", "ref.rsf")
    same(gr.fft1("in.rsf", n1=510, opt=True), "ref.rsf")


def test_ifft1_restores_the_time_axis(work):
    c = gr.open("in.rsf")
    back = gr.ifft1(gr.fft1(c))
    assert back.axes == c.axes
    assert back.keys == c.keys  # the fft1_ keys are gone again
    np.testing.assert_allclose(back.data, c.data, atol=1e-5)
    gb("fft1", "in.rsf", "spec.rsf")
    gb("fft1", "--inv", "spec.rsf", "ref.rsf")
    same(gr.ifft1(gr.open("spec.rsf")), "ref.rsf")


def test_bandpass_reads_d1_from_the_axes(work):
    gb("bandpass", "--flo=5", "--fhi=60", "in.rsf", "ref.rsf")
    same(gr.bandpass("in.rsf", flo=5, fhi=60), "ref.rsf")


def test_window_by_coordinate_matches_gb(work):
    gb("window", "--min=1=0.5", "--max=1=1.2", "--f=2=4", "--j=2=3", "--n=3=1", "in.rsf", "ref.rsf")
    w = gr.window("in.rsf", min={1: 0.5}, max={1: 1.2}, f={2: 4}, j={2: 3}, n={3: 1})
    same(w, "ref.rsf")
    assert w.axes[0].o == pytest.approx(0.5) and w.axes[1].d == 75.0


def test_transp_and_smooth_match_gb(work):
    gb("transp", "--plane=13", "in.rsf", "ref.rsf")
    same(gr.transp("in.rsf", plane=13), "ref.rsf")
    gb("smooth", "--rect=1=5", "--rect=2=2", "in.rsf", "ref.rsf")
    same(gr.smooth("in.rsf", rect={1: 5, 2: 2}), "ref.rsf")


def test_a_chain_matches_a_pipeline(work):
    gb("bandpass", "--flo=5", "--fhi=60", "in.rsf", "a.rsf")
    gb("window", "--n=1=256", "a.rsf", "b.rsf")
    gb("fft1", "b.rsf", "ref.rsf")
    same(gr.fft1(gr.window(gr.bandpass("in.rsf", flo=5, fhi=60), n={1: 256})), "ref.rsf")


def test_written_cube_is_read_by_gb(work):
    spec = gr.fft1(gr.window("in.rsf", n={2: 10}))
    spec.write("spec.rsf")
    gb("fft1", "--inv", "spec.rsf", "back.rsf")  # gb reads the header python wrote
    back = gr.open("back.rsf")
    assert back.axes == gr.window("in.rsf", n={2: 10}).axes
    assert gr.open("spec.rsf").history[-1] == f"# fft1 {gr.__version__} < -"  # stamped as gb stamps a pipe


def test_history_records_each_call(work):
    out = gr.fft1(gr.bandpass("in.rsf", flo=5, fhi=60), opt=True)
    assert out.history[:1] == ["# made by the test"]
    assert out.history[-2].startswith("# bandpass ") and "flo:5" in out.history[-2]
    assert out.history[-1].startswith("# fft1 ") and "opt:y" in out.history[-1]


def test_plain_arrays_stay_plain(work):
    a = np.asarray(gr.open("in.rsf").data)
    assert isinstance(gr.fft1(a), np.ndarray)
    assert isinstance(gr.window(a, n={1: 10}), np.ndarray)
    np.testing.assert_array_equal(gr.bandpass(a, d={1: 0.004}, flo=5, fhi=60), gr.bandpass("in.rsf", flo=5, fhi=60).data)
    with pytest.raises(ValueError, match="Nyquist"):  # a plain array's d1 is 1 unless given
        gr.bandpass(a, flo=5, fhi=60)
    with pytest.raises(ValueError, match="come from the file's axes"):
        gr.bandpass("in.rsf", d={1: 0.002}, flo=5, fhi=60)


def test_axes_must_match_the_data():
    with pytest.raises(ValueError, match="axes count"):
        Cube(np.zeros((3, 4)), (Axis(3), Axis(4)))
    c = Cube(np.zeros((3, 4)))  # unit axes when none are given
    assert c.axes == (Axis(4), Axis(3))
    with pytest.raises(ValueError, match="positive sampling interval"):
        gr.fft1(Cube(np.zeros((3, 4), "f4"), (Axis(4, 0.0), Axis(3))))


def test_gabbro_io_rsf_files_are_cubes(work):
    rsf = pytest.importorskip("gabbro.io.rsf")
    f = rsf.open("in.rsf")
    gb("fft1", "in.rsf", "ref.rsf")
    same(gr.fft1(f), "ref.rsf")


def test_cube_and_axis_are_the_rust_types():
    assert type(Axis(3)).__module__ == "gabbro_rs" and gr.Cube is gr.kernels.Cube
    a = Axis(4, 0.5, 1.0, "Time", "s")
    with pytest.raises(AttributeError):
        a.n = 5  # immutable
    np.testing.assert_array_equal(a.coords(), [1.0, 1.5, 2.0, 2.5])
    assert repr(a) == "Axis(n=4, d=0.5, o=1, label='Time', unit='s')"


def test_pickle_round_trip(work):
    import pickle

    c = gr.fft1("in.rsf")
    back = pickle.loads(pickle.dumps(c))
    assert back.axes == c.axes and back.keys == c.keys and back.history == c.history
    np.testing.assert_array_equal(back.data, c.data)


def test_replace_and_copies():
    c = Cube(np.zeros((3, 4), "f4"), keys={"survey": "x"})
    c.keys["survey"] = "changed"  # keys and history are copies
    assert c.keys == {"survey": "x"}
    r = c.replace(axes=(Axis(4, 0.004, 0.0, "Time", "s"), Axis(3)), keys={"line": 7})
    assert r.axes[0].label == "Time" and r.keys == {"line": 7} and c.axes[0].label is None
    with pytest.raises(ValueError, match="axes count"):
        c.replace(data=np.zeros((2, 4)))
    odd = Cube(np.zeros(3, "f4"), keys={"n1": 4})  # any key in a cube; RSF refuses its own names
    with pytest.raises(ValueError, match="can't be a free key"):
        odd.write("odd.rsf")


def test_keys_set_in_python_are_written_like_gb_writes_them(work):
    Cube(np.zeros((2, 3), "f4"), keys={"line": 7, "survey": "north"}).write("k.rsf")
    text = Path("k.rsf").read_bytes().split(b"\x0c\x0c\x04")[0].decode()
    assert "line=7\n" in text and 'survey="north"' in text


CHAIN = ["bandpass --flo=5 --fhi=60", "window --n=1=256 --j=2=2", "fft1"]


def test_chain_matches_the_piped_tools(work):
    gb("bandpass", "--flo=5", "--fhi=60", "in.rsf", "a.rsf")
    gb("window", "--n=1=256", "--j=2=2", "a.rsf", "b.rsf")
    gb("fft1", "b.rsf", "ref.rsf")
    same(gr.chain("in.rsf", *CHAIN), "ref.rsf")            # from a path, read by rust
    same(gr.chain(gr.open("in.rsf"), *CHAIN), "ref.rsf")   # from a cube
    assert gr.chain("in.rsf", *CHAIN, out="out.rsf") is None
    same(gr.open("out.rsf"), "ref.rsf")
    h = gr.open("out.rsf").history
    assert [x.split()[1] for x in h[-3:]] == ["bandpass", "window", "fft1"]


def test_chain_matches_gb_chain_and_takes_word_lists(work):
    words = " : ".join(CHAIN).split()
    subprocess.run([GB, "chain", "in.rsf", "ref.rsf", "--", *words], check=True)
    same(gr.chain("in.rsf", ["bandpass", "--flo=5", "--fhi=60"], "window --n=1=256 --j=2=2", "fft1"), "ref.rsf")


def test_chain_through_a_whole_cube_step(work):
    steps = ["smooth --rect=1=5 --rect=2=3", "transp --plane=13", "window --n=2=2", "fft1"]
    gb("chain", "in.rsf", "ref.rsf", "--", *" : ".join(steps).split())
    same(gr.chain("in.rsf", *steps), "ref.rsf")


def test_chain_of_a_plain_array_stays_plain():
    a = np.random.default_rng(3).standard_normal((4, 64)).astype("f4")
    out = gr.chain(a, "smooth --rect=1=3", "window --n=1=32")
    assert isinstance(out, np.ndarray) and out.shape == (4, 32)
    np.testing.assert_array_equal(out, gr.window(gr.smooth(a, rect={1: 3}), n={1: 32}))


def test_chain_refusals_name_the_step(work):
    with pytest.raises(ValueError, match="no tool named 'nope'"):
        gr.chain("in.rsf", "nope")
    with pytest.raises(ValueError, match="bandpass: .*Nyquist"):
        gr.chain("in.rsf", "bandpass --fhi=400")
    with pytest.raises(ValueError, match="the files are the chain's"):
        gr.chain("in.rsf", "window --n=1=3 other.rsf")


def test_never_overwrites_its_own_input(work):
    before = Path("in.rsf").read_bytes()
    with pytest.raises(ValueError, match="also an input"):
        gr.chain("in.rsf", "window --n=1=50", out="in.rsf")
    with pytest.raises(ValueError, match="also an input"):
        gr.chain("in.rsf", "window --n=1=50", out="in.rsf")
    c = gr.open("in.rsf")
    with pytest.raises(ValueError, match="also an input"):
        c.write("in.rsf")  # its samples are mapped from this file's binary
    with pytest.raises(ValueError, match="also an input"):
        gr.chain(c, "window --n=1=50", out="in.rsf")
    assert Path("in.rsf").read_bytes() == before
    np.testing.assert_array_equal(gr.open("in.rsf").data, c.data)


def test_a_refusing_step_leaves_an_existing_output_alone(work):
    Path("exists.rsf").write_bytes(b"keep me")
    with pytest.raises(ValueError, match="fft1"):
        gr.chain("in.rsf", "fft1 --inv", out="exists.rsf")
    with pytest.raises(ValueError, match="fft1"):
        gr.chain(gr.open("in.rsf"), "fft1 --inv", out="exists.rsf")
    assert Path("exists.rsf").read_bytes() == b"keep me"


def test_zero_dimensional_input_is_refused_not_a_panic():
    for call in (lambda: gr.window(np.float32(1)), lambda: gr.chain(np.float32(1), "window"),
                 lambda: gr.chain(np.float32(1), "smooth --rect=1=3")):
        with pytest.raises(ValueError):
            call()


def test_errors_raise_the_exception_for_their_kind(work):
    with pytest.raises(OSError, match="cannot open"):
        gr.open("no-such-file.rsf")             # a file that failed
    with pytest.raises(ValueError, match="d1="):
        gr.fft1(Cube(np.zeros((3, 4), "f4"), (Axis(4, 0.0), Axis(3))))  # an input the tool refuses
    with pytest.raises(ValueError, match="plane=11"):
        gr.transp(np.zeros((2, 3)), plane=11)


def test_an_axis_holds_any_count_but_a_negative_one():
    assert Axis(0).n == 0 and Axis(2**40).n == 2**40
    with pytest.raises(ValueError, match="an axis holds"):
        Axis(-1)


def test_rsf_refuses_complex128_before_writing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = gr.fft1(Cube(np.zeros((2, 8), "f8"), (Axis(8, 0.004), Axis(2))))
    assert spec.dtype == np.complex128
    with pytest.raises(ValueError, match="no data_format for complex128"):
        spec.write("spec.rsf")
    assert not (tmp_path / "spec.rsf").exists()
    spec.write("spec.zarr")
    assert gr.open("spec.zarr").dtype == np.complex128


@pytest.mark.parametrize("dt", ["i8", "u2", "i1", "u8"])
def test_any_integer_goes_through_a_store_and_a_stream_but_not_rsf(tmp_path, monkeypatch, dt):
    monkeypatch.chdir(tmp_path)
    a = (np.arange(24).reshape(4, 6) * 3).astype(dt)
    c = Cube(a, (Axis(6, 0.5), Axis(4)))
    for name in ("x.zarr", "x.arrows"):
        c.write(name)
        back = gr.open(name)
        assert back.dtype == np.dtype(dt) and np.array_equal(back.data, a)
        w = gr.window(name, n={1: 2})
        assert w.dtype == np.dtype(dt) and np.array_equal(w.data, a[:, :2])
    with pytest.raises(ValueError, match=f"no data_format for {np.dtype(dt).name}"):
        c.write("x.rsf")
    assert not (tmp_path / "x.rsf").exists()


def test_rsf_refuses_more_than_nine_axes_before_writing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    c = Cube(np.zeros((2,) * 10, "f4"))
    with pytest.raises(ValueError, match="at most 9 axes"):
        c.write("ten.rsf")
    assert not (tmp_path / "ten.rsf").exists()
    c.write("ten.zarr")
    assert gr.open("ten.zarr").axes == c.axes


def test_a_store_round_trips_a_cube(work):
    c = gr.open("in.rsf")
    c.write("c.zarr")
    assert (work / "c.zarr" / "zarr.json").is_file()
    s = gr.open("c.zarr")
    assert s.axes == c.axes and s.keys == c.keys and s.history[0] == "# made by the test"
    np.testing.assert_array_equal(s.data, c.data)
    gb("window", "c.zarr", "back.rsf")  # gb reads the store python wrote
    same(s, "back.rsf")


def test_a_store_holds_big_endian_and_complex_data_native(work):
    c = gr.open("in.rsf")
    big = c.replace(data=c.data.astype(">f4"))
    big.write("big.zarr")
    s = gr.open("big.zarr")
    assert s.dtype == np.dtype("=f4")
    np.testing.assert_array_equal(s.data, c.data)
    spec = gr.fft1(gr.window("in.rsf", n={2: 4}))
    spec.write("spec.zarr")
    assert gr.open("spec.zarr").dtype == np.complex64


def test_chain_reads_and_writes_stores(work):
    gb("window", "in.rsf", "in.zarr")
    gr.chain("in.zarr", "bandpass --flo=5 --fhi=60", "transp", out="out.zarr")
    gb("bandpass", "--flo=5", "--fhi=60", "in.rsf", "a.rsf")
    gb("transp", "a.rsf", "ref.rsf")
    same(gr.open("out.zarr"), "ref.rsf")


def test_python_history_is_the_cli_stamp(work):
    w = gr.window("in.rsf", n={1: 256}, j={2: 2}, max={1: 1.5})
    assert w.history[-1] == f"# window {gr.__version__} n:1:256 j:2:2 max:1:1.5 < in.rsf"
    gb("window", "--n=1=256", "--j=2=2", "--max=1=1.5", "in.rsf", "ref.rsf")
    assert gr.open("ref.rsf").history[-1] == w.history[-1]
    assert gr.smooth("in.rsf", rect=(5, 3)).history[-1] == f"# smooth {gr.__version__} rect:1:5,2:3 < in.rsf"


def test_shortcuts_in_memory():
    c = Cube.zeros([Axis(8, d=0.004, label="t"), 4])
    assert isinstance(c.data, np.ndarray) and c.shape == (4, 8) and c.dtype == np.float32 and not c.data.any()
    assert c.axes[0].label == "t" and c.axes[1] == Axis(4)
    assert Cube.full([3, 2], 1.5, "f8").data.tolist() == [[1.5, 1.5, 1.5]] * 2
    assert Cube.empty([2], "i2").dtype == np.int16


class Wrapped:
    """An array-like that isn't numpy: shape, dtype and indexing only."""

    def __init__(self, a):
        self._a = a
        self.shape, self.dtype = a.shape, a.dtype

    def __getitem__(self, k):
        return self._a[k]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._a, dtype)


def test_any_array_like_is_kept_as_is():
    w = Wrapped(np.arange(6, dtype="f4").reshape(2, 3))
    c = Cube(w)
    assert c.data is w and c.shape == (2, 3) and c.ndim == 2 and [a.n for a in c.axes] == [3, 2]
    np.testing.assert_array_equal(np.asarray(c), w._a)
    # a list is still an array's contents, not storage
    assert isinstance(Cube([[1.0, 2.0]]).data, np.ndarray)


def test_missing_zarr_does_not_load_a_store_into_memory(work, monkeypatch):
    gr.open("in.rsf").write("c.zarr")
    monkeypatch.setitem(__import__("sys").modules, "zarr", None)
    for writable in (False, True):
        with pytest.raises(ImportError, match="zarr"):
            gr.open("c.zarr", writable=writable)
    with pytest.raises(ImportError, match="zarr"):
        Cube.zeros([4], path="z.zarr")


def test_compressed_store_opens_lazily(work):
    import zarr

    gr.open("in.rsf").write("c.zarr", compression="pcodec")
    c = gr.open("c.zarr")
    assert isinstance(c.data, zarr.Array)
    np.testing.assert_array_equal(c.data[0], np.asarray(gr.open("in.rsf"))[0])
