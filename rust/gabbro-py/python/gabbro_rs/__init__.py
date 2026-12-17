# gabbro's kernels in process, with the axes a ``gb`` tool keeps.
#
# Written by Joseph Capriotti, Terra AI,
# December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
"""gabbro's kernels in process, with the axes a ``gb`` tool keeps.

Every function takes either a plain array or a cube. A plain array goes
in and a plain array comes out, as numpy users expect. A :class:`Cube`
(or an RSF file object, or a path to one) goes in and a :class:`Cube`
comes out, with its axes, header keys and history updated by the same
code the ``gb`` tool uses for its output header (``fft1`` gives a
frequency axis, ``window`` new origins and intervals, ``bandpass`` reads
``d1`` from the axes). So

>>> import gabbro_rs as gr
>>> spec = gr.fft1(gr.bandpass(gr.open("shots.rsf"), flo=5, fhi=60))
>>> spec.write("spec.rsf")

does what ``gb bandpass --flo=5 --fhi=60 shots.rsf | gb fft1 > spec.rsf``
does, without a subprocess or an intermediate file.

``Cube`` and ``Axis`` are Rust types (the core's ``Meta`` and ``Axis``),
so Python and the CLI share one implementation of every header rule.
Axes are listed axis 1 first, and axis 1 is numpy's last axis: a cube
of shape ``(n3, n2, n1)`` has ``axes == (axis1, axis2, axis3)``.

A cube's samples can be any array-like: numpy, or a ``zarr.Array`` for a
cube on disk:

>>> c = gr.Cube.zeros([gr.Axis(1000, 0.004), 600, 5], path="shots.zarr")
>>> c.data[2] = traces
>>> gr.smooth(gr.open("shots.zarr"), rect={1: 5})

Tools read a store-backed cube a chunk at a time, never whole, and
``np.asarray(cube)`` reads all of it.

``out=`` naming the store a cube reads from is refused for a
``zarr.Array``, but not for one wrapped in something else (dask, xarray),
which hides where its samples live: that store is replaced before it is
read. Write to another name.
"""

from . import _gabbro_rs as kernels
from ._gabbro_rs import Axis, Cube, __version__ as __version__, chain, open


def _tool(name):
    """A python function for ``gb <name>``: its options as keywords, parsed
    by the tool's own parser and run through the same pipeline."""

    def run(src, /, *, out=None, reldatapath=None, absdatapath=None, compression=None, d=None, o=None, **options):
        return kernels.run_tool(name, src, out=out, reldatapath=reldatapath, absdatapath=absdatapath, compression=compression, d=d, o=o, **options)

    run.__name__ = run.__qualname__ = name
    run.__module__ = __name__
    run.__doc__ = (
        f"{name}(src, /, *, out=None, reldatapath=None, absdatapath=None, compression=None, d=None, o=None, **options)\n\n"
        f"``gb {name}`` in process. Each option is a keyword: ``--flo=5`` is ``flo=5``, a flag is\n"
        "``flag=True``, a per-axis ``--n=1=256`` is ``n={1: 256}`` (or a sequence by axis, None\n"
        "leaving an axis alone), and a hyphen is an underscore. ``src`` is a path, a cube or a\n"
        "plain array (whose axes ``d`` and ``o`` give, per axis). With ``out`` the result is\n"
        "written there and None returned; otherwise it comes back as a cube, or a plain array\n"
        "for one.\n\n" + kernels.tool_help(name)
    )
    return run


_TOOLS = kernels.tool_names()
globals().update({_name: _tool(_name) for _name in _TOOLS})


def ifft1(src, /, **options):
    """``fft1(src, inv=True, ...)``: a half spectrum back to real traces."""
    return fft1(src, inv=True, **options)  # noqa: F821 (made from the registry above)


__all__ = ["Axis", "Cube", "open", "chain", "ifft1", "kernels", *_TOOLS]
