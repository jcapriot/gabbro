// the Cube and Axis classes: the core's Meta and Axis with a numpy array,
// and turning a call's input into a cube (a Cube, an RSF file object, a
// path) and its result back into one with a history line.
//
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The gabbro authors
// Provenance: original work.

use std::path::{Path, PathBuf};

use gabbro_core::io::rsf::is_reserved;
use gabbro_core::meta::history_line_ok;
use gabbro_core::io::zarr::{attribute_json, chunk_shape, meta_of_json};
use gabbro_core::{Axis, Kv, Meta, Value};
use numpy::{PyArray1, PyUntypedArray};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType};

use crate::io::{dtype_from, open, write_rsf};
use crate::{err, counts_of_shape};

/// Axis(n, d=1.0, o=0.0, label=None, unit=None)
///
/// One axis: n samples from o in steps of d, with an optional label and
/// unit. Immutable; the core's `Axis`.
#[pyclass(name = "Axis", module = "gabbro_rs", frozen, eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyAxis(Axis);

#[pymethods]
impl PyAxis {
    #[new]
    #[pyo3(signature = (n, d=1.0, o=0.0, label=None, unit=None))]
    fn new(n: i64, d: f64, o: f64, label: Option<String>, unit: Option<String>) -> PyResult<Self> {
        let n = usize::try_from(n).map_err(|_| PyValueError::new_err(format!("an axis holds 0 or more samples, not {n}")))?;
        Ok(PyAxis(Axis { n, d, o, label, unit }))
    }

    #[getter]
    fn n(&self) -> usize {
        self.0.n
    }
    #[getter]
    fn d(&self) -> f64 {
        self.0.d
    }
    #[getter]
    fn o(&self) -> f64 {
        self.0.o
    }
    #[getter]
    fn label(&self) -> Option<String> {
        self.0.label.clone()
    }
    #[getter]
    fn unit(&self) -> Option<String> {
        self.0.unit.clone()
    }

    /// The sample coordinates, o + d * arange(n).
    fn coords<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let a = &self.0;
        PyArray1::from_vec(py, (0..a.n).map(|i| a.o + a.d * i as f64).collect())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        // label and unit as python writes a str (or None)
        let s = |v: &Option<String>| -> PyResult<String> {
            match v {
                Some(x) => Ok(PyString::new(py, x).repr()?.to_string()),
                None => Ok("None".into()),
            }
        };
        let a = &self.0;
        Ok(format!("Axis(n={}, d={}, o={}, label={}, unit={})", a.n, a.d, a.o, s(&a.label)?, s(&a.unit)?))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        let a = &slf.get().0;
        let args = (a.n, a.d, a.o, a.label.clone(), a.unit.clone()).into_pyobject(slf.py())?;
        Ok((slf.get_type(), args))
    }
}

/// An axis from a gabbro_rs.Axis or any object with `n`, `d`, `o`, `label`
/// and `unit` attributes (`gabbro.io.rsf.Axis`, a namedtuple).
pub(crate) fn axis_from(ob: &Bound<'_, PyAny>) -> PyResult<Axis> {
    if let Ok(a) = ob.cast::<PyAxis>() {
        return Ok(a.get().0.clone());
    }
    let s = |name: &str| -> PyResult<Option<String>> {
        let v = ob.getattr(name)?;
        if v.is_none() { Ok(None) } else { Ok(Some(v.str()?.to_string())) }
    };
    Ok(Axis {
        n: ob.getattr("n")?.extract()?,
        d: ob.getattr("d")?.extract()?,
        o: ob.getattr("o")?.extract()?,
        label: s("label")?,
        unit: s("unit")?,
    })
}

/// A key's value from python: an int (or numpy integer) or a float (or
/// anything with `__float__`) as that number, anything else (a bool
/// included) as its str().
fn value_from(v: &Bound<'_, PyAny>) -> PyResult<Value> {
    if v.is_instance_of::<PyBool>() {
        return Ok(Value::Str(v.str()?.to_string()));
    }
    if v.is_instance_of::<PyInt>() || v.hasattr("__index__")? {
        return Ok(Value::Int(v.extract()?));
    }
    if v.is_instance_of::<PyFloat>() || v.hasattr("__float__")? {
        return Ok(Value::Float(v.extract()?));
    }
    Ok(Value::Str(v.str()?.to_string()))
}

/// Free header keys from a dict (or pairs), each an int, a float or text.
pub(crate) fn keys_from(ob: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Kv>> {
    let Some(ob) = ob else { return Ok(Vec::new()) };
    let pairs: Vec<(String, Bound<'_, PyAny>)> = match ob.cast::<PyDict>() {
        Ok(d) => d.iter().map(|(k, v)| Ok((k.extract()?, v))).collect::<PyResult<_>>()?,
        Err(_) => ob.try_iter()?.map(|kv| kv?.extract()).collect::<PyResult<_>>()?,
    };
    let mut m = Meta::default();
    for (k, v) in pairs {
        m.set(&k, value_from(&v)?).map_err(err)?;
    }
    Ok(m.keys)
}

/// The counts of an array-like's axes (its `shape` reversed), axis 1 first.
pub(crate) fn counts_of(data: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    Ok(counts_of_shape(&data.getattr("shape")?.extract::<Vec<usize>>()?))
}

/// Whether `ob` can be a cube's storage as it is: anything with a `shape`,
/// a `dtype` and indexing (numpy, a `zarr.Array`, h5py, dask). A list or
/// a tuple is an array's contents instead.
pub(crate) fn is_storage(ob: &Bound<'_, PyAny>) -> PyResult<bool> {
    if ob.is_instance_of::<PyList>() || ob.is_instance_of::<PyTuple>() {
        return Ok(false);
    }
    if !(ob.hasattr("shape")? && ob.hasattr("dtype")? && ob.hasattr("__getitem__")?) {
        return Ok(false);
    }
    // a dtype numpy reads (a torch tensor's isn't), else it is converted
    Ok(ob.py().import("numpy")?.call_method1("dtype", (ob.getattr("dtype")?,)).is_ok())
}

/// `ob` as storage: itself when it is one, else `np.asanyarray(ob)`.
fn storage<'py>(ob: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if is_storage(ob)? { Ok(ob.clone()) } else { ob.py().import("numpy")?.call_method1("asanyarray", (ob,)) }
}

/// The header a store's "gabbro" attribute gives (a `zarr.Array`, or
/// anything with an `attrs` mapping holding one), or None. `name` names it
/// in messages.
pub(crate) fn header_of(py: Python<'_>, storage: &Bound<'_, PyAny>, name: &Path) -> PyResult<Option<Meta>> {
    let Ok(attrs) = storage.getattr("attrs") else { return Ok(None) };
    if !attrs.call_method1("__contains__", ("gabbro",)).and_then(|b| b.extract::<bool>()).unwrap_or(false) {
        return Ok(None);
    }
    let all = PyDict::new(py);
    all.set_item("gabbro", attrs.get_item("gabbro")?)?;
    let text: String = py.import("json")?.call_method1("dumps", (all,))?.extract()?;
    let shape: Vec<u64> = storage.getattr("shape")?.extract()?;
    meta_of_json(name, &shape, &text).map(Some).map_err(err)
}

/// The "gabbro" attribute for `meta`, as a python object to store.
fn attribute_of<'py>(py: Python<'py>, meta: &Meta) -> PyResult<Bound<'py, PyAny>> {
    py.import("json")?.call_method1("loads", (attribute_json(meta),))
}

fn check_history(history: &[String]) -> PyResult<()> {
    match history.iter().find(|h| !history_line_ok(h)) {
        Some(h) => Err(PyValueError::new_err(format!("a history line is one line: {h:?}"))),
        None => Ok(()),
    }
}

/// Axes from `Axis` objects, axis-like ones, or counts (a count `n` is
/// `Axis(n)`).
fn axes_from(items: &[Bound<'_, PyAny>]) -> PyResult<Vec<Axis>> {
    items
        .iter()
        .map(|a| match a.extract::<i64>() {
            Ok(n) if a.cast::<PyAxis>().is_err() => Ok(PyAxis::new(n, 1.0, 0.0, None, None)?.0),
            _ => axis_from(a),
        })
        .collect()
}

/// What `Cube.zeros`, `empty` and `full` make: numpy storage, or with
/// `path` a new zarr store in the layout gb writes.
#[allow(clippy::too_many_arguments, reason = "the python call's keywords")]
fn shortcut(
    py: Python<'_>,
    how: &str,
    axes: Vec<Bound<'_, PyAny>>,
    fill: Option<Bound<'_, PyAny>>,
    dtype: Option<Bound<'_, PyAny>>,
    keys: Option<&Bound<'_, PyAny>>,
    history: Option<Vec<String>>,
    path: Option<PathBuf>,
) -> PyResult<Cube> {
    let history = history.unwrap_or_default();
    check_history(&history)?;
    let meta = Meta { axes: axes_from(&axes)?, keys: keys_from(keys)?, history };
    let shape: Vec<usize> = meta.counts().into_iter().rev().collect();
    let np = py.import("numpy")?;
    let dt = match dtype {
        Some(d) => np.call_method1("dtype", (d,))?,
        None => np.call_method1("dtype", ("f4",))?,
    };
    let Some(path) = path else {
        let data = match &fill {
            Some(f) => np.call_method1("full", (shape, f, dt))?,
            None => np.call_method1(how, (shape, dt))?,
        };
        return Cube::make(&data, meta);
    };
    if path.extension().is_some_and(|e| e == "rsf" || e == "arrows" || e == "arrow") {
        return Err(PyValueError::new_err(format!(
            "{}: a cube on disk is a zarr store; name it something other than .rsf or .arrows",
            path.display()
        )));
    }
    if meta.axes.is_empty() {
        return Err(PyValueError::new_err("a store needs at least one axis"));
    }
    // a type gb can read back, so the store works with every tool
    dtype_from(dt.cast()?)?;
    let zarr = py.import("zarr")?;
    if path.exists() {
        return Err(PyValueError::new_err(format!("{} exists; a new store is never written over something", path.display())));
    }
    let shape64: Vec<u64> = shape.iter().map(|&n| n as u64).collect();
    let attrs = PyDict::new(py);
    attrs.set_item("gabbro", attribute_of(py, &meta)?)?;
    let kw = PyDict::new(py);
    kw.set_item("store", path.to_string_lossy())?;
    kw.set_item("shape", &shape)?;
    kw.set_item("chunks", chunk_shape(&shape64, dt.getattr("itemsize")?.extract()?))?;
    kw.set_item("dtype", &dt)?;
    match fill {
        Some(f) => kw.set_item("fill_value", f)?,
        None => kw.set_item("fill_value", 0)?,
    }
    kw.set_item("compressors", py.None())?;
    kw.set_item("zarr_format", 3)?;
    kw.set_item("attributes", attrs)?;
    kw.set_item("overwrite", false)?;
    let arr = zarr.call_method("create_array", (), Some(&kw))?;
    Cube::make(&arr, meta)
}

/// Cube(data, axes=None, keys=None, history=None)
///
/// An array with what its header says: the axes (axis 1 first,
/// numpy's last), the free keys and the history lines. What a `gb` tool
/// reads and writes, held in memory or memory-mapped. Axes default to unit
/// ones (d=1, o=0). The core's `Meta` and a numpy array; `keys` and
/// `history` return copies, and `replace` makes a changed cube.
#[pyclass(name = "Cube", module = "gabbro_rs", subclass)]
pub(crate) struct Cube {
    data: Py<PyAny>,
    meta: Meta,
}

impl Cube {
    pub(crate) fn make(data: &Bound<'_, PyAny>, meta: Meta) -> PyResult<Cube> {
        let data = storage(data)?;
        meta.check_counts(&counts_of(&data)?).map_err(err)?;
        Ok(Cube { data: data.unbind(), meta })
    }
}

#[pymethods]
impl Cube {
    #[new]
    #[pyo3(signature = (data, axes=None, keys=None, history=None))]
    fn new(
        data: &Bound<'_, PyAny>,
        axes: Option<Vec<Bound<'_, PyAny>>>,
        keys: Option<&Bound<'_, PyAny>>,
        history: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let py = data.py();
        let arr = storage(data)?;
        // a zarr array brings its header, unless the call gives one
        let name = arr.getattr("store").and_then(|s| s.str()).map(|s| s.to_string()).unwrap_or_else(|_| "the array".into());
        let base = header_of(py, &arr, Path::new(&name))?;
        let axes = match (axes, &base) {
            (Some(a), _) => a.iter().map(axis_from).collect::<PyResult<_>>()?,
            (None, Some(m)) => m.axes.clone(),
            (None, None) => Meta::of_shape(&counts_of(&arr)?).axes,
        };
        let keys = match (keys, &base) {
            (None, Some(m)) => m.keys.clone(),
            (k, _) => keys_from(k)?,
        };
        let history = history.or_else(|| base.map(|m| m.history)).unwrap_or_default();
        check_history(&history)?;
        Cube::make(&arr, Meta { axes, keys, history })
    }

    #[getter]
    fn data(&self, py: Python<'_>) -> Py<PyAny> {
        self.data.clone_ref(py)
    }

    #[getter]
    fn axes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.meta.axes.iter().map(|a| PyAxis(a.clone())))
    }

    #[getter]
    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for kv in &self.meta.keys {
            match &kv.val {
                Value::Int(i) => d.set_item(&kv.key, i)?,
                Value::Float(f) => d.set_item(&kv.key, f)?,
                Value::Str(t) => d.set_item(&kv.key, t)?,
            }
        }
        Ok(d)
    }

    #[getter]
    fn history(&self) -> Vec<String> {
        self.meta.history.clone()
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.data.bind(py).getattr("shape")
    }

    #[getter]
    fn ndim(&self, py: Python<'_>) -> PyResult<usize> {
        self.data.bind(py).getattr("shape")?.len()
    }

    /// zeros(axes, dtype="f4", *, keys=None, history=None, path=None)
    ///
    /// A cube of zeros over `axes` (`Axis` objects or counts, axis 1
    /// first). In memory by default; with `path`, a new zarr store there
    /// (zarr-python), laid out as `gb` writes one, where a chunk never
    /// written takes no space and reads as zero.
    #[classmethod]
    #[pyo3(signature = (axes, dtype=None, *, keys=None, history=None, path=None))]
    fn zeros(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        axes: Vec<Bound<'_, PyAny>>,
        dtype: Option<Bound<'_, PyAny>>,
        keys: Option<&Bound<'_, PyAny>>,
        history: Option<Vec<String>>,
        path: Option<PathBuf>,
    ) -> PyResult<Cube> {
        shortcut(py, "zeros", axes, None, dtype, keys, history, path)
    }

    /// empty(axes, dtype="f4", *, keys=None, history=None, path=None)
    ///
    /// As `zeros`, without setting the samples in memory (a store reads
    /// zeros until written).
    #[classmethod]
    #[pyo3(signature = (axes, dtype=None, *, keys=None, history=None, path=None))]
    fn empty(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        axes: Vec<Bound<'_, PyAny>>,
        dtype: Option<Bound<'_, PyAny>>,
        keys: Option<&Bound<'_, PyAny>>,
        history: Option<Vec<String>>,
        path: Option<PathBuf>,
    ) -> PyResult<Cube> {
        shortcut(py, "empty", axes, None, dtype, keys, history, path)
    }

    /// full(axes, fill, dtype="f4", *, keys=None, history=None, path=None)
    ///
    /// As `zeros`, every sample `fill` (a store's fill value).
    #[classmethod]
    #[pyo3(signature = (axes, fill, dtype=None, *, keys=None, history=None, path=None))]
    #[allow(clippy::too_many_arguments, reason = "the python call's keywords")]
    fn full(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        axes: Vec<Bound<'_, PyAny>>,
        fill: Bound<'_, PyAny>,
        dtype: Option<Bound<'_, PyAny>>,
        keys: Option<&Bound<'_, PyAny>>,
        history: Option<Vec<String>>,
        path: Option<PathBuf>,
    ) -> PyResult<Cube> {
        shortcut(py, "full", axes, Some(fill), dtype, keys, history, path)
    }

    /// Write the cube's axes, keys and history to its store's "gabbro"
    /// attribute: for a cube over a writable zarr store, whose samples are
    /// already on disk.
    fn save_header(&self, py: Python<'_>) -> PyResult<()> {
        let data = self.data.bind(py);
        let writable = data.hasattr("attrs")?
            && data.getattr("read_only").and_then(|r| r.extract::<bool>()).is_ok_and(|r| !r);
        if !writable {
            return Err(PyTypeError::new_err("only a cube backed by a writable zarr store keeps its header on disk"));
        }
        let new = PyDict::new(py);
        new.set_item("gabbro", attribute_of(py, &self.meta)?)?;
        data.getattr("attrs")?.call_method1("update", (new,))?;
        Ok(())
    }

    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.data.bind(py).getattr("dtype")
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let np = py.import("numpy")?;
        let kw = PyDict::new(py);
        kw.set_item("dtype", dtype)?;
        if copy == Some(true) {
            kw.set_item("copy", true)?;
            np.call_method("array", (self.data.bind(py),), Some(&kw))
        } else {
            np.call_method("asarray", (self.data.bind(py),), Some(&kw))
        }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let ax: Vec<String> =
            self.meta.axes.iter().map(|a| format!("{}[{}]", a.label.as_deref().unwrap_or("?"), a.n)).collect();
        Ok(format!("<Cube {} axes=({})>", self.data.bind(py).getattr("dtype")?, ax.join(", ")))
    }

    /// A cube with some parts replaced and the rest kept.
    #[pyo3(signature = (*, data=None, axes=None, keys=None, history=None))]
    fn replace(
        &self,
        py: Python<'_>,
        data: Option<&Bound<'_, PyAny>>,
        axes: Option<Vec<Bound<'_, PyAny>>>,
        keys: Option<&Bound<'_, PyAny>>,
        history: Option<Vec<String>>,
    ) -> PyResult<Cube> {
        let meta = Meta {
            axes: match axes {
                Some(a) => a.iter().map(axis_from).collect::<PyResult<_>>()?,
                None => self.meta.axes.clone(),
            },
            keys: if keys.is_some() { keys_from(keys)? } else { self.meta.keys.clone() },
            history: history.unwrap_or_else(|| self.meta.history.clone()),
        };
        Cube::make(data.unwrap_or(self.data.bind(py)), meta)
    }

    /// write(path, *, reldatapath=None, absdatapath=None)
    ///
    /// Write the cube as an RSF file with the `gb` tools' writer, so the
    /// binary goes where a tool's would and the header reads the same:
    /// packed unless asked, reldatapath= a directory relative to the header
    /// (True for beside it), or absdatapath= a directory to mirror the
    /// header's under (True for gabbro/rsf in the user's cache directory). RSF has no data_format for
    /// complex128, int64, int8 or the unsigned types past uint8, so a cube
    /// of one of those is refused: write it to a zarr store instead.
    /// Zarr compression can be none (default), portable, fast, compact or pcodec.
    #[pyo3(signature = (path, *, reldatapath=None, absdatapath=None, compression=None))]
    fn write(
        &self,
        py: Python<'_>,
        path: PathBuf,
        reldatapath: Option<&Bound<'_, PyAny>>,
        absdatapath: Option<&Bound<'_, PyAny>>,
        compression: Option<&str>,
    ) -> PyResult<()> {
        write_rsf(py, self.data.bind(py), &self.meta, &path, crate::pipeline::layout(reldatapath, absdatapath)?, crate::io::preset(compression)?)
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        let py = slf.py();
        let c = slf.borrow();
        let args = (c.data.clone_ref(py), c.axes(py)?, c.keys(py)?, c.history()).into_pyobject(py)?;
        Ok((slf.get_type(), args))
    }
}

/// `x` as a cube's data and header when it carries axes (a Cube, an RSF
/// file object, a path), else None for a plain array.
pub(crate) fn to_cube<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Option<(Bound<'py, PyAny>, Meta)>> {
    if let Ok(c) = x.cast::<Cube>() {
        let c = c.borrow();
        return Ok(Some((c.data.bind(py).clone(), c.meta.clone())));
    }
    if x.is_instance_of::<PyString>() || x.hasattr("__fspath__")? {
        let c = open(py, x.extract()?, false)?;
        return Ok(Some((c.data.bind(py).clone(), c.meta)));
    }
    if x.hasattr("axes")? && x.hasattr("__array__")? && x.cast::<PyUntypedArray>().is_err() {
        // gabbro.io.rsf.RsfFile: its axes, header and history
        let axes = x.getattr("axes")?.try_iter()?.map(|a| axis_from(&a?)).collect::<PyResult<_>>()?;
        let mut keys = Vec::new();
        if let Ok(h) = x.getattr("header") && let Ok(d) = h.cast::<PyDict>() {
            for (k, v) in d.iter() {
                let k: String = k.extract()?;
                if !is_reserved(&k) {
                    keys.push(Kv::new(k, v.str()?.to_string()));
                }
            }
        }
        let mut history = x.getattr("history").ok();
        if let Some(h) = &history && h.is_callable() {
            history = Some(h.call0()?);
        }
        let history = history.map(|h| h.extract::<Vec<String>>()).transpose()?.unwrap_or_default();
        let data = py.import("numpy")?.call_method1("asarray", (x,))?;
        return Ok(Some((data, Meta { axes, keys, history })));
    }
    Ok(None)
}
