# tools over cubes that aren't numpy: a zarr store in a directory (read by the core), and any other array-like (read a slab of rows at a time).
#
# Written by Joseph Capriotti, Terra AI,
# December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.

# Each gives what the same samples give from numpy.

import numpy as np
import pytest
import zarr

import gabbro_rs as g
from gabbro_rs import Axis, Cube

RNG = np.random.default_rng(7)
# a row of the slowest axis is 2.4 MB, so the 8 MiB slabs and chunks hold
# 3 rows and the cube takes 2 of each
A = RNG.standard_normal((5, 600, 1000)).astype("f4")
AXES = (Axis(1000, 0.004), Axis(600), Axis(5))


class Wrapped:
    """An array-like over numpy that records its reads and refuses a whole read."""

    def __init__(self, a, order="="):
        self.a, self.order, self.reads = a, order, []

    shape = property(lambda s: s.a.shape)
    dtype = property(lambda s: s.a.dtype.newbyteorder(s.order))

    def __getitem__(self, k):
        self.reads.append(k)
        assert k != slice(None), "read whole"
        return self.a[k].astype(self.dtype)

    def __array__(self, *a, **k):
        raise AssertionError("read whole")


def store(tmp_path, name="s.zarr", a=A, axes=AXES):
    c = Cube.zeros(axes, a.dtype, path=tmp_path / name, history=["# made here"])
    c.data[:] = a
    return c


def same(x, y):
    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_store_backed_cube_matches_the_numpy_path(tmp_path):
    c = store(tmp_path)
    assert len(list((tmp_path / "s.zarr" / "c").iterdir())) == 2
    same(g.smooth(c, rect={1: 3}), g.smooth(Cube(A, AXES), rect={1: 3}))


def test_route2_uses_the_cube_header(tmp_path):
    c = store(tmp_path)
    c2 = c.replace(axes=[Axis(1000, 0.002), Axis(600), Axis(5)])
    got = g.bandpass(c2, flo=5, fhi=60)
    same(got, g.bandpass(Cube(A, c2.axes), flo=5, fhi=60))
    assert got.axes == c2.axes
    assert not np.array_equal(np.asarray(got), np.asarray(g.bandpass(c, flo=5, fhi=60)))


def test_a_remote_like_zarr_array_goes_by_slabs():
    z = zarr.create_array(store=zarr.storage.MemoryStore(), shape=A.shape, chunks=(2, 600, 1000), dtype="f4")
    z[:] = A
    same(g.smooth(Cube(z, AXES), rect={1: 3}), g.smooth(Cube(A, AXES), rect={1: 3}))


def test_any_array_like_goes_by_slabs():
    w = Wrapped(A)
    same(g.smooth(Cube(w, AXES), rect={1: 3}), g.smooth(Cube(A, AXES), rect={1: 3}))
    assert len(w.reads) > 1


def test_big_endian_slabs_are_converted():
    got = g.smooth(Cube(Wrapped(A, ">"), AXES), rect={1: 3})
    assert got.dtype == np.dtype("=f4")
    same(got, g.smooth(Cube(A, AXES), rect={1: 3}))


def test_bare_array_likes_come_back_plain(tmp_path):
    store(tmp_path)
    z = zarr.open_array(tmp_path / "s.zarr", mode="r")
    for x in (z, Wrapped(A)):
        got = g.window(x, n={1: 3})
        assert isinstance(got, np.ndarray)
        np.testing.assert_array_equal(got, A[..., :3])


def test_history_names_the_store(tmp_path):
    c = store(tmp_path)
    assert g.smooth(c, rect={1: 3}).history[-1].endswith(f"< {(tmp_path / 's.zarr').resolve()}")
    assert g.smooth(Cube(Wrapped(A), AXES), rect={1: 3}).history[-1].endswith("< -")


def test_out_cannot_overwrite_the_cubes_store(tmp_path):
    c = store(tmp_path)
    with pytest.raises(ValueError, match="also an input"):
        g.smooth(c, rect={1: 3}, out=tmp_path / "s.zarr")
    same(g.open(tmp_path / "s.zarr"), A)


def test_cube_write_streams_other_storage(tmp_path):
    w = Wrapped(A)
    Cube(w, AXES).write(tmp_path / "w.zarr")
    assert len(w.reads) > 1
    same(g.open(tmp_path / "w.zarr"), A)
    c = store(tmp_path)
    c.write(tmp_path / "x.rsf")
    back = g.open(tmp_path / "x.rsf")
    same(back, A)
    assert back.axes == AXES and back.history == ["# made here"]
    with pytest.raises(ValueError, match="also an input"):
        c.write(tmp_path / "s.zarr")


def test_zero_length_store_through_a_tool(tmp_path):
    c = Cube.zeros([0, 5], path=tmp_path / "e.zarr")
    got = g.window(c, n={2: 2})
    assert got.shape == (2, 0)


def test_out_cannot_overwrite_a_group_holding_the_cubes_array(tmp_path):
    grp = zarr.open_group(tmp_path / "grp.zarr", mode="w")
    a = grp.create_array("a", shape=(2, 8), dtype="f4", chunks=(2, 8))
    a[:] = 1.0
    with pytest.raises(ValueError, match="also an input"):
        g.smooth(Cube(a), rect={1: 3}, out=tmp_path / "grp.zarr")
    assert (np.asarray(zarr.open_group(tmp_path / "grp.zarr", mode="r")["a"]) == 1.0).all()


def test_a_store_the_core_cannot_decode_goes_by_slabs(tmp_path):
    z = zarr.create_array(tmp_path / "b.zarr", shape=(3, 64), chunks=(2, 64), dtype="f4",
                          compressors=zarr.codecs.BloscCodec())
    z[:] = A[0, :3, :64]
    same(g.smooth(Cube(z), rect={1: 3}), g.smooth(Cube(A[0, :3, :64].copy()), rect={1: 3}))


class NotNumpyDtype:
    """Shape, dtype and indexing, but a dtype numpy can't read (a torch tensor's)."""

    shape = (2, 3)
    dtype = "torch.float32"

    def __getitem__(self, k):
        return np.zeros(self.shape, "f4")[k]

    def __array__(self, dtype=None, copy=None):
        return np.zeros(self.shape, "f4")


def test_an_array_like_with_a_foreign_dtype_is_converted():
    c = Cube(NotNumpyDtype())
    assert isinstance(c.data, np.ndarray)
    assert g.smooth(c, rect={1: 3}).shape == (2, 3)
