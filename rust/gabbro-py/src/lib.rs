// python bindings over gabbro-core: the same kernels as the gb tools, called
// in process on numpy arrays (memmaps included), and the same header rules
// through a Cube that wraps the core's Meta.
//
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The gabbro authors
// Provenance: original work.

//! Axis numbering follows RSF, as the tools do: axis 1 is the fastest
//! (numpy's last) axis, so `rect={1: 5}` smooths along `a.shape[-1]`.
//! Per-axis arguments take `{axis: value}` or a sequence by axis, as the
//! CLI takes `--rect=1=5`.
//!
//! Every function takes a plain array or a cube. A plain array gives back
//! a plain array. A `Cube`, an RSF file object (`gabbro.io.rsf.RsfFile`)
//! or a path gives back a `Cube` whose axes and keys come from the same
//! core function the `gb` tool uses for its header (`fft1::forward_meta`,
//! `window::window_meta`, ...), plus a history line for the call.
//!
//! A cube's storage is any array-like. Tools read it by kind, never whole:
//! a numpy array (a memmap included) in place, a `zarr.Array` in a local
//! directory by the core's own Zarr reader, and anything else a slab of
//! whole rows of its slowest axis at a time through its indexing
//! (`slabs`). `open` gives a cube over `zarr.open_array` for a store.
//!
//! A native, C-contiguous, aligned float32 or float64 array (a memmap
//! included) is used in place. Anything else (a big-endian `xdr_float`
//! memmap, a misaligned packed one, a strided or Fortran-ordered view, ints,
//! a list) is converted once with `np.require` first.

mod arrays;
mod pipeline;
mod cube;
mod io;
mod slabs;

use gabbro_core::VERSION;
use pyo3::exceptions::{PyMemoryError, PyOSError, PyValueError};
use pyo3::prelude::*;

use crate::pipeline::{chain, run_tool, tool_help, tool_names};
use crate::cube::{Cube, PyAxis};
use crate::io::open;

/// A core error as the python exception for its kind: a refused input or
/// request is ValueError, a failed file or stream OSError, memory that
/// could not be had MemoryError.
pub(crate) fn err(e: gabbro_core::Error) -> PyErr {
    use gabbro_core::ErrorKind;
    let msg = e.message().to_string();
    match e.kind() {
        ErrorKind::Invalid => PyValueError::new_err(msg),
        ErrorKind::Io => PyOSError::new_err(msg),
        ErrorKind::OutOfMemory => PyMemoryError::new_err(msg),
    }
}

/// The axis counts (axis 1 first) of a numpy shape.
pub(crate) fn counts_of_shape(shape: &[usize]) -> Vec<usize> {
    shape.iter().rev().copied().collect()
}

#[pymodule]
fn _gabbro_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", VERSION)?;
    m.add_class::<PyAxis>()?;
    m.add_class::<Cube>()?;
    m.add_function(wrap_pyfunction!(open, m)?)?;
    m.add_function(wrap_pyfunction!(chain, m)?)?;
    m.add_function(wrap_pyfunction!(run_tool, m)?)?;
    m.add_function(wrap_pyfunction!(tool_names, m)?)?;
    m.add_function(wrap_pyfunction!(tool_help, m)?)?;
    Ok(())
}
