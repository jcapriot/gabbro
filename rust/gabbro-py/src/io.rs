// files: open an RSF file into a Cube, and the numpy dtype of each RSF
// format (and back).
//
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The gabbro authors
// Provenance: original work.

use std::path::{Path, PathBuf};

use gabbro_core::io::{Reader, Sink, Source, Writer};
use gabbro_core::io::rsf::Encoding;
use gabbro_core::io::zarr::Compression;
use gabbro_core::{Dtype, Layout, Meta};
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::arrays::{mapped_files, raw_bytes};
use crate::cube::Cube;
use crate::slabs::{source_of, stream};
use crate::err;

/// The numpy dtype, in host order, of samples of `d`.
pub(crate) fn numpy_dtype(d: Dtype) -> &'static str {
    match d {
        Dtype::I8 => "i1",
        Dtype::I16 => "=i2",
        Dtype::I32 => "=i4",
        Dtype::I64 => "=i8",
        Dtype::U8 => "u1",
        Dtype::U16 => "=u2",
        Dtype::U32 => "=u4",
        Dtype::U64 => "=u8",
        Dtype::F32 => "=f4",
        Dtype::F64 => "=f8",
        Dtype::C32 => "=c8",
        Dtype::C64 => "=c16",
    }
}

/// The sample type of numpy's `dtype`, in either byte order.
pub(crate) fn dtype_from(dt: &Bound<'_, PyArrayDescr>) -> PyResult<Dtype> {
    Ok(match (dt.kind(), dt.itemsize()) {
        (b'i', 1) => Dtype::I8,
        (b'i', 2) => Dtype::I16,
        (b'i', 4) => Dtype::I32,
        (b'i', 8) => Dtype::I64,
        (b'u', 1) => Dtype::U8,
        (b'u', 2) => Dtype::U16,
        (b'u', 4) => Dtype::U32,
        (b'u', 8) => Dtype::U64,
        (b'f', 4) => Dtype::F32,
        (b'f', 8) => Dtype::F64,
        (b'c', 8) => Dtype::C32,
        (b'c', 16) => Dtype::C64,
        _ => {
            return Err(PyTypeError::new_err(format!(
                "no gabbro sample type for dtype {dt}: a signed or unsigned integer, float32 or 64, or complex64 or 128"
            )))
        }
    })
}

/// Open a Zarr store lazily, memory-map RSF samples where possible,
/// or read an Arrow stream into memory. Only Zarr supports writable access.
#[pyfunction]
#[pyo3(signature = (path, *, writable=false))]
pub(crate) fn open(py: Python<'_>, path: PathBuf, writable: bool) -> PyResult<Cube> {
    if path.join("zarr.json").is_file() {
        let z = py.import("zarr")?;
        let kw = PyDict::new(py);
        kw.set_item("mode", if writable { "r+" } else { "r" })?;
        let arr = z.call_method("open_array", (path.to_string_lossy(),), Some(&kw))?;
        let meta = crate::cube::header_of(py, &arr, &path)?;
        let meta = match meta {
            Some(m) => m,
            None => Meta::of_shape(&crate::cube::counts_of(&arr)?),
        };
        return Cube::make(&arr, meta);
    }
    let mut opened = Reader::open(Some(&path)).map_err(err)?;
    if writable {
        return Err(PyValueError::new_err(format!("{}: only a zarr store opens writable", path.display())));
    }
    let meta = opened.meta();
    let shape: Vec<usize> = meta.counts().into_iter().rev().collect();
    let np = py.import("numpy")?;
    let dtype = opened.dtype();
    let dt = numpy_dtype(dtype);
    let inp = match &mut opened {
        Reader::Rsf(i) if i.binary.is_some() => i,
        other => {
            let n: usize = shape.iter().product::<usize>() * dtype.size();
            let mut buf = vec![0u8; n];
            match other {
                Reader::Zarr(z) => py.detach(|| z.read(&mut buf)),
                Reader::Arrow(a) => py.detach(|| a.read(&mut buf).and_then(|()| a.end())),
                // a binary not in a file of its own: text, parsed at open
                Reader::Rsf(i) => i.read_exact(&mut buf),
            }
            .map_err(err)?;
            let flat = np.call_method1("frombuffer", (pyo3::types::PyBytes::new(py, &buf), dt))?;
            return Cube::make(&flat.call_method1("reshape", (shape,))?, meta);
        }
    };
    // xdr is mapped as numpy's big-endian floats
    let on_disk = if inp.header.encoding == Encoding::Xdr { ">f4" } else { dt };
    let data = match &inp.binary {
        Some((file, off)) if shape.iter().all(|&n| n > 0) => {
            let kw = PyDict::new(py);
            kw.set_item("dtype", on_disk)?;
            kw.set_item("mode", "r")?;
            kw.set_item("offset", off)?;
            kw.set_item("shape", shape)?;
            np.call_method("memmap", (file,), Some(&kw))?
        }
        _ => np.call_method1("empty", (shape, dt))?,
    };
    Cube::make(&data, meta)
}

/// Write `data` with the header `meta` through the `gb` tools' writer
/// (`Cube.write`): a zarr store, an arrow stream for a `.arrows` name, or
/// RSF for a `.rsf` name. RSF refuses a type it has no data_format for
/// (complex128, int64 and others) before anything is written. Samples in
/// the other byte order are written in this one.
pub(crate) fn write_rsf(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    meta: &Meta,
    path: &Path,
    layout: Layout,
    compression: Option<Compression>,
) -> PyResult<()> {
    if data.cast::<PyUntypedArray>().is_err() {
        // not numpy: streamed a slab at a time, never over the store it is read from
        let mut s = source_of(py, data, &meta.counts())?;
        let inputs: Vec<PathBuf> = s.store.iter().cloned().collect();
        return py
            .detach(|| -> gabbro_core::Result<()> {
                let mut out = Writer::create_with_compression(Some(path), meta, s.dtype, None, layout, &inputs, compression)?;
                stream(&mut s, meta, &mut out)?;
                out.finish()
            })
            .map_err(err);
    }
    let mapped = mapped_files(data)?;
    let mut data = data.clone();
    // never over the file the data is mapped from (a cube from open(), written back)
    let dt = data.getattr("dtype")?;
    let dt = dt.cast::<PyArrayDescr>()?;
    let dtype = dtype_from(dt)?;
    let mut out = Writer::create_with_compression(Some(path), meta, dtype, None, layout, &mapped, compression).map_err(err)?;
    out.start(meta, dtype).map_err(err)?;
    if dt.is_native_byteorder() == Some(false) {
        data = data.call_method1("astype", (numpy_dtype(dtype),))?;
    }
    let (bytes, _, _) = raw_bytes(py, &data)?;
    out.write(bytes.as_slice()?).map_err(err)?;
    out.finish().map_err(err)
}


pub(crate) fn preset(name: Option<&str>) -> PyResult<Option<Compression>> {
    name.map(str::parse).transpose().map_err(PyValueError::new_err)
}
