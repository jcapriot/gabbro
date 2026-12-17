# cubes on disk: zarr-python stores made and opened from python, in the layout gb writes, and read by gb.
#
# Written by Joseph Capriotti, Terra AI,
# December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.

import json

import numpy as np
import pytest
import zarr

import gabbro_rs as gr
from gabbro_rs import Axis, Cube

from test_cube import GB, gb, work  # noqa: E402,F401 (the fixture and the binary)

needs_gb = pytest.mark.skipif(not __import__("pathlib").Path(GB).is_file(), reason="no gb binary")


def test_shortcuts_on_disk(tmp_path):
    c = Cube.zeros([Axis(8, d=0.004), 4], path=tmp_path / "z.zarr", history=["# made here"])
    assert isinstance(c.data, zarr.Array) and c.shape == (4, 8) and c.dtype == np.float32
    c.data[1] = np.arange(8)
    back = gr.open(tmp_path / "z.zarr")
    assert isinstance(back.data, zarr.Array) and back.data.read_only
    np.testing.assert_array_equal(np.asarray(back), np.asarray(c))
    assert np.asarray(back)[1].tolist() == list(range(8)) and not np.asarray(back)[0].any()
    assert back.history == ["# made here"] and back.axes[0].d == 0.004
    assert Cube.full([4], 2.0, path=tmp_path / "f.zarr").data[:].tolist() == [2.0] * 4


@needs_gb
def test_python_stores_match_gb_stores(work):  # noqa: F811 (the fixture from test_cube)
    gb("window", "in.rsf", "g.zarr")
    ref = gr.open("in.rsf")
    p = Cube.zeros(ref.axes, path="p.zarr", keys=ref.keys, history=ref.history)
    p.data[:] = np.asarray(ref)
    g_meta, p_meta = (json.loads((work / s / "zarr.json").read_text()) for s in ("g.zarr", "p.zarr"))
    for k in ("shape", "chunk_grid", "data_type", "codecs", "fill_value"):
        assert g_meta[k] == p_meta[k], k
    np.testing.assert_array_equal(np.asarray(gr.open("g.zarr")), np.asarray(ref))
    gb("window", "p.zarr", "back.rsf")  # gb reads the store python made
    back = gr.open("back.rsf")
    assert back.axes == ref.axes and back.keys == ref.keys
    np.testing.assert_array_equal(np.asarray(back), np.asarray(ref))


def test_shortcuts_refuse_existing_and_non_store_paths(tmp_path):
    (tmp_path / "there").mkdir()
    with pytest.raises(ValueError, match="exists"):
        Cube.zeros([4], path=tmp_path / "there")
    Cube.zeros([4], path=tmp_path / "s.zarr")
    with pytest.raises(ValueError, match="exists"):
        Cube.zeros([4], path=tmp_path / "s.zarr")
    for name in ("x.rsf", "x.arrows", "x.arrow"):
        with pytest.raises(ValueError, match="zarr store"):
            Cube.empty([4], path=tmp_path / name)
        assert not (tmp_path / name).exists()


def test_zero_length_axis_on_disk(tmp_path):
    c = Cube.zeros([0, 5], path=tmp_path / "e.zarr")
    assert c.shape == (5, 0) and np.asarray(c).shape == (5, 0)
    back = gr.open(tmp_path / "e.zarr")
    assert back.shape == (5, 0) and [a.n for a in back.axes] == [0, 5]


def test_open_writable(work):  # noqa: F811 (the fixture from test_cube)
    gb("window", "in.rsf", "w.zarr")
    c = gr.open("w.zarr", writable=True)
    c.data[0, 0, :] = 1.0
    assert (np.asarray(gr.open("w.zarr"))[0, 0] == 1.0).all()
    with pytest.raises(ValueError, match="only a zarr store opens writable"):
        gr.open("in.rsf", writable=True)


def test_save_header(tmp_path):
    Cube.zeros([4, 2], path=tmp_path / "h.zarr")
    c = gr.open(tmp_path / "h.zarr", writable=True)
    c.replace(history=["# a line"], axes=[Axis(4, d=2.0), Axis(2)]).save_header()
    back = gr.open(tmp_path / "h.zarr")
    assert back.history == ["# a line"] and back.axes[0].d == 2.0
    with pytest.raises(TypeError, match="writable zarr store"):
        back.save_header()
    with pytest.raises(TypeError, match="writable zarr store"):
        Cube(np.zeros(3)).save_header()


def test_complex128_and_int16_stores(tmp_path):
    for dt in ("c16", "i2"):
        c = Cube.full([3, 2], 7, dt, path=tmp_path / f"{dt}.zarr")
        back = gr.open(tmp_path / f"{dt}.zarr")
        assert back.dtype == np.dtype(dt)
        np.testing.assert_array_equal(np.asarray(back), np.full((2, 3), 7, dt))
        np.testing.assert_array_equal(np.asarray(c), np.asarray(back))


def test_a_zarr_array_brings_its_header(tmp_path):
    Cube.zeros([Axis(4, o=3.0, label="t")], path=tmp_path / "a.zarr", history=["# h"])
    c = Cube(zarr.open_array(tmp_path / "a.zarr", mode="r"))
    assert c.axes[0].o == 3.0 and c.axes[0].label == "t" and c.history == ["# h"]
    # given axes win
    assert Cube(zarr.open_array(tmp_path / "a.zarr", mode="r"), axes=[Axis(4)]).axes[0].o == 0.0


@pytest.mark.parametrize("preset,codec", [
    ("none", "bytes"), ("portable", "zstd"), ("fast", "blosc"),
    ("compact", "blosc"), ("pcodec", "numcodecs.pcodec"),
])
def test_lossless_compression(tmp_path, preset, codec):
    data = np.random.default_rng(13).normal(size=(32, 2048)).astype("f4")
    data.view("u4")[0, :5] = [0, 0x80000000, 0x7fc12345, 0x7f800000, 1]
    path = tmp_path / "traces.zarr"
    Cube(data).write(path, compression=preset)
    meta = json.loads((path / "zarr.json").read_text())
    assert meta["codecs"][-1]["name"] == codec
    arr = zarr.open_array(str(path), mode="r+")
    assert arr[:].tobytes() == data.tobytes()
    # Rewrite in Python, then force the core reader by passing the path.
    arr[:] = data[::-1]
    assert np.asarray(gr.window(path)).tobytes() == data[::-1].tobytes()
    gr.chain(path, "window", out=tmp_path / "copy", compression=preset)
    assert np.asarray(gr.open(tmp_path / "copy")).tobytes() == data[::-1].tobytes()


def test_compression_errors(tmp_path):
    with pytest.raises(ValueError, match="compression"):
        gr.window(np.ones(8, dtype="f4"), compression="fast")
    path = tmp_path / "out.zarr"
    gr.window(np.ones(8, dtype="f4"), out=path, compression="fast")
    with pytest.raises(ValueError, match="pcodec"):
        Cube(np.ones(8, dtype="u1")).write(path, compression="pcodec")
    assert gr.open(path).dtype == np.float32
