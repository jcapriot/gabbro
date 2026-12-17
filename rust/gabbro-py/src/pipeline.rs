// chain(): several tools as one pipeline, in process, over a cube, an
// array or a file, with the gb tools' own option parsers.
//
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The gabbro authors
// Provenance: original work.

use std::path::PathBuf;

use gabbro_core::pipeline::{run_files, Bytes, Collect, Pipeline};
use gabbro_core::io::{Reader, Writer};
use gabbro_cli::tools::{find, Tool, TOOLS};
use gabbro_core::{Layout, Meta, Result};
use numpy::{PyArrayDescr, PyUntypedArray};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use clap::ArgAction;
use pyo3::types::{PyBool, PyDict, PyList, PyString, PyTuple};

use crate::arrays::{from_bytes, mapped_files, raw_bytes};
use crate::cube::{counts_of, is_storage, to_cube, Cube};
use crate::slabs::source_of;
use crate::io::{dtype_from, numpy_dtype};
use crate::err;

/// The words of `gb chain`: each step a string in the tool's own options
/// ("bandpass --flo=5 --fhi=60", split as a shell would) or a list of
/// words, with ':' between steps.
fn words(py: Python<'_>, steps: &[Bound<'_, PyAny>]) -> PyResult<Vec<String>> {
    if steps.is_empty() {
        return Err(PyValueError::new_err("chain() needs at least one step"));
    }
    let shlex = py.import("shlex")?;
    let mut out = Vec::new();
    for (i, s) in steps.iter().enumerate() {
        if i > 0 {
            out.push(":".to_string());
        }
        let w: Vec<String> = if s.is_instance_of::<PyString>() { shlex.call_method1("split", (s,))?.extract()? } else { s.extract()? };
        out.extend(w);
    }
    Ok(out)
}

/// Where an RSF output's binary goes, from the python keywords, as the
/// tools' --rsf-reldatapath and --rsf-absdatapath say it: `reldatapath` is
/// a directory relative to the header (True for beside it), and
/// `absdatapath` a directory to mirror the header's under (True for
/// gabbro/rsf in the user's cache directory). Neither is packed.
pub(crate) fn layout(reldatapath: Option<&Bound<'_, PyAny>>, absdatapath: Option<&Bound<'_, PyAny>>) -> PyResult<Layout> {
    // None and False ask for nothing, True for the default directory
    let dir = |v: Option<&Bound<'_, PyAny>>, what: &str| -> PyResult<Option<Option<PathBuf>>> {
        let Some(v) = v.filter(|v| !v.is_none()) else { return Ok(None) };
        if let Ok(b) = v.cast::<PyBool>() {
            return Ok(b.is_true().then_some(None));
        }
        if v.is_instance_of::<PyString>() || v.hasattr("__fspath__")? {
            return Ok(Some(Some(v.extract()?)));
        }
        Err(PyTypeError::new_err(format!("{what} is a directory (a str or os.PathLike) or True")))
    };
    Ok(match (dir(reldatapath, "reldatapath")?, dir(absdatapath, "absdatapath")?) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "reldatapath and absdatapath put the binary in two different places; give one",
            ))
        }
        (Some(d), None) => Layout::Relative(d.unwrap_or_else(|| PathBuf::from("."))),
        (None, Some(root)) => Layout::Absolute(root),
        (None, None) => Layout::Auto,
    })
}

/// chain(src, *steps, out=None, reldatapath=None, absdatapath=None, compression=None)
///
/// Run several tools as one pipeline, as `gb chain` does: each step is a
/// tool and its options in the tool's own command-line form, e.g.
/// `chain("shots.rsf", "bandpass --flo=5 --fhi=60", "window --n=1=256",
/// "fft1")`. Steps that work on whole traces are fused, a block of
/// traces at a time, so no intermediate exists whole. `src` is a path (read
/// by the core, never through numpy), a cube or a plain array. With `out`
/// the result is written there (as `gb` would place it) and None returned;
/// otherwise it comes back as a cube (or a plain array, for one), in the
/// formats the tools would have written. The GIL is released throughout.
#[pyfunction]
#[pyo3(signature = (src, *steps, out=None, reldatapath=None, absdatapath=None, compression=None))]
pub(crate) fn chain<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    steps: Vec<Bound<'py, PyAny>>,
    out: Option<&Bound<'py, PyAny>>,
    reldatapath: Option<&Bound<'py, PyAny>>,
    absdatapath: Option<&Bound<'py, PyAny>>,
    compression: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    run(py, src, &words(py, &steps)?, out_path(out)?, layout(reldatapath, absdatapath)?, crate::io::preset(compression)?, None, None)
}

/// run_tool(name, src, /, *, out=None, reldatapath=None, absdatapath=None, compression=None, d=None, o=None, **options)
///
/// One tool, its options given as keywords and turned into the tool's own
/// command-line words, parsed by the tool's clap parser and run through
/// the same pipeline `gb` runs: `flo=5` is `--flo=5`, `pad=True` is
/// `--pad`, a per-axis `n={1: 256}` (or `n=(256,)`) is `--n=1=256`, and a
/// list is a comma list. `d` and `o` give a plain array's axes, the same
/// way per axis (defaults 1 and 0). gabbro_rs.window and the rest are this.
#[pyfunction]
#[pyo3(signature = (name, src, /, *, out=None, reldatapath=None, absdatapath=None, compression=None, d=None, o=None, **options))]
#[allow(clippy::too_many_arguments, reason = "the python call's keywords")]
pub(crate) fn run_tool<'py>(
    py: Python<'py>,
    name: &str,
    src: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    reldatapath: Option<&Bound<'py, PyAny>>,
    absdatapath: Option<&Bound<'py, PyAny>>,
    compression: Option<&str>,
    d: Option<&Bound<'py, PyAny>>,
    o: Option<&Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let words = tool_words(name, options)?;
    let axes = |what: &str, v: Option<&Bound<'py, PyAny>>| -> PyResult<Vec<(usize, f64)>> {
        v.map(|v| axis_items(what, v)?.into_iter().map(|(ax, x)| Ok((ax, x.extract::<f64>()?))).collect()).transpose().map(Option::unwrap_or_default)
    };
    let (d, o) = (axes("d", d)?, axes("o", o)?);
    run(py, src, &words, out_path(out)?, layout(reldatapath, absdatapath)?, crate::io::preset(compression)?, Some(&d), Some(&o))
}

/// `out` is where to write the result, so a path (a str or os.PathLike).
/// A cube or an array there is refused by name: the result comes back as
/// one when `out` is left out, and nothing is written into an existing one.
fn out_path(out: Option<&Bound<'_, PyAny>>) -> PyResult<Option<PathBuf>> {
    let Some(out) = out else { return Ok(None) };
    if out.is_none() {
        return Ok(None);
    }
    if out.is_instance_of::<PyString>() || out.hasattr("__fspath__")? {
        return Ok(Some(out.extract()?));
    }
    let kind = out.get_type().qualname()?.to_string();
    let a = if kind.starts_with(['a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U']) || kind == "ndarray" { "an" } else { "a" };
    Err(PyTypeError::new_err(format!(
        "out is the path to write to, not {a} {kind} (leave it unset and the result comes back as a cube, or as an array for an array)"
    )))
}

/// The tools `run_tool` takes: every tool that can be a pipeline step.
#[pyfunction]
pub(crate) fn tool_names() -> Vec<&'static str> {
    TOOLS.iter().filter(|t| t.step.is_some()).map(|t| t.name).collect()
}

/// A tool's help, as `gb <name> --help` prints it.
#[pyfunction]
pub(crate) fn tool_help(name: &str) -> PyResult<String> {
    let tool = step_tool(name)?;
    Ok(tool.cli().render_long_help().to_string())
}

fn step_tool(name: &str) -> PyResult<&'static Tool> {
    find(name).filter(|t| t.step.is_some()).ok_or_else(|| PyValueError::new_err(format!("no tool named '{name}'")))
}

/// The options python handles itself (the files, and the output's place
/// and layout), which a tool's keywords may not name.
const ROUTING: &[&str] = &["files", "out", "pack", "binary", "verbose"];

/// A per-axis value's items: `{axis: value}`, or a sequence by axis from
/// 1 with None leaving an axis alone.
fn axis_items<'py>(key: &str, v: &Bound<'py, PyAny>) -> PyResult<Vec<(usize, Bound<'py, PyAny>)>> {
    if let Ok(dict) = v.cast::<PyDict>() {
        return dict
            .iter()
            .map(|(k, x)| Ok((k.extract::<usize>().map_err(|_| PyTypeError::new_err(format!("{key} takes axis numbers as keys")))?, x)))
            .filter(|r| r.as_ref().map_or(true, |(_, x)| !x.is_none()))
            .collect();
    }
    if v.is_instance_of::<PyString>() || v.try_iter().is_err() {
        return Err(PyTypeError::new_err(format!("{key} is per axis: {{axis: value}} or a sequence by axis")));
    }
    let mut out = Vec::new();
    for (i, x) in v.try_iter()?.enumerate() {
        let x = x?;
        if !x.is_none() {
            out.push((i + 1, x));
        }
    }
    Ok(out)
}

/// One value as a command-line word: an int as written, a float as the
/// shortest token that reads back, a string as is.
fn word(key: &str, v: &Bound<'_, PyAny>) -> PyResult<String> {
    if v.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!("{key} takes a value, not True or False")));
    }
    if let Ok(i) = v.extract::<i64>() {
        return Ok(i.to_string());
    }
    if let Ok(f) = v.extract::<f64>() {
        return Ok(f.to_string());
    }
    if let Ok(s) = v.extract::<String>() {
        return Ok(s);
    }
    Err(PyTypeError::new_err(format!("{key} takes a number or a string, not {}", v.get_type().name()?)))
}

/// The tool's command-line words for these keywords, each found among the
/// tool's own clap arguments (an underscore standing for a hyphen).
fn tool_words(name: &str, options: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<String>> {
    let cmd = step_tool(name)?.cli();
    let mut w = vec![name.to_string()];
    let Some(options) = options else { return Ok(w) };
    for (k, v) in options.iter() {
        let key: String = k.extract()?;
        if v.is_none() {
            continue;
        }
        let dashed = key.replace('_', "-");
        let arg = cmd
            .get_arguments()
            .find(|a| a.get_id() == key.as_str() || a.get_id() == dashed.as_str())
            .filter(|a| a.get_long().is_some() && !ROUTING.contains(&a.get_id().as_str()))
            .ok_or_else(|| PyTypeError::new_err(format!("{name}() got an unexpected keyword '{key}'")))?;
        let long = format!("--{}", arg.get_long().unwrap_or_default());
        let per_axis = arg.get_value_names().is_some_and(|n| n.iter().any(|s| s.as_str().starts_with("AXIS=")));
        if matches!(arg.get_action(), ArgAction::SetTrue) {
            let on: bool = v.extract().map_err(|_| PyTypeError::new_err(format!("{key} is a flag: True or False")))?;
            if on {
                w.push(long);
            }
        } else if per_axis {
            for (ax, x) in axis_items(&key, &v)? {
                w.push(format!("{long}={ax}={}", word(&key, &x)?));
            }
        } else if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() {
            let items: Vec<String> = v.try_iter()?.map(|x| word(&key, &x?)).collect::<PyResult<_>>()?;
            w.push(format!("{long}={}", items.join(",")));
        } else {
            w.push(format!("{long}={}", word(&key, &v)?));
        }
    }
    Ok(w)
}

/// Run the pipeline `words` describe over `src`: what chain() and every
/// tool function do. `d` and `o` set a plain array's axes.
#[allow(clippy::too_many_arguments, reason = "the python call's keywords")]
fn run<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    words: &[String],
    out: Option<PathBuf>,
    layout: Layout,
    compression: Option<gabbro_core::io::zarr::Compression>,
    d: Option<&[(usize, f64)]>,
    o: Option<&[(usize, f64)]>,
) -> PyResult<Bound<'py, PyAny>> {
    if compression.is_some() && out.is_none() {
        return Err(PyValueError::new_err("compression requires a Zarr output path"));
    }
    let axes_given = d.is_some_and(|v| !v.is_empty()) || o.is_some_and(|v| !v.is_empty());
    // the history names the input file the chain reads, or a pipe ("-")
    // for samples handed over from python
    let path: Option<PathBuf> =
        if src.is_instance_of::<PyString>() || src.hasattr("__fspath__")? { Some(src.extract()?) } else { None };
    let parse = |input: Option<PathBuf>| -> PyResult<Pipeline> { gabbro_cli::tools::chain::parse(words, &[input]).map_err(err) };
    let p = parse(path)?;

    // a path: the core reads it, mapped or streamed, as gb would
    if src.is_instance_of::<PyString>() || src.hasattr("__fspath__")? {
        if axes_given {
            return Err(PyValueError::new_err("d and o come from the file's axes"));
        }
        let path: PathBuf = src.extract()?;
        let result = py.detach(|| -> Result<Collect> {
            let mut inp = Reader::open(Some(&path))?;
            match &out {
                Some(o) => {
                    // every refusal before the output exists, and never the input itself
                    let (out_meta, out_dtype) = p.header(&inp.meta(), inp.dtype())?;
                    let mut sink = Writer::create_with_compression(Some(o), &out_meta, out_dtype, None, layout, &inp.files(), compression)?;
                    run_files(&p, &mut inp, &mut sink)?;
                    sink.finish()?;
                    Ok(Collect::default())
                }
                None => {
                    let mut sink = Collect::default();
                    run_files(&p, &mut inp, &mut sink)?;
                    Ok(sink)
                }
            }
        });
        let collected = result.map_err(err)?;
        return if out.is_some() { Ok(py.None().into_bound(py)) } else { finish(py, collected, true) };
    }

    // a cube or a plain array: its samples as bytes in its format
    let cube = to_cube(py, src)?;
    let is_cube = cube.is_some();
    let (data, meta) = match cube {
        Some(_) if axes_given => return Err(PyValueError::new_err("d and o come from the cube's axes")),
        Some((data, m)) => (data, m),
        None => {
            let data = if is_storage(src)? { src.clone() } else { py.import("numpy")?.call_method1("asarray", (src,))? };
            let counts = counts_of(&data)?;
            let mut m = Meta::of_shape(&counts);
            for (&(ax, v), what) in d.unwrap_or_default().iter().map(|p| (p, "d")).chain(o.unwrap_or_default().iter().map(|p| (p, "o"))) {
                let Some(a) = m.axes.get_mut(ax - 1).filter(|_| ax >= 1) else {
                    return Err(PyValueError::new_err(format!("{what}: axis {ax} is not one of the array's {}", counts.len())));
                };
                if what == "d" { a.d = v } else { a.o = v }
            }
            (data, m)
        }
    };
    if data.cast::<PyUntypedArray>().is_err() {
        // not numpy: a local zarr store read by the core, anything else in
        // slabs through its own indexing, so it is never loaded whole
        let mut s = source_of(py, &data, &meta.counts())?;
        // the history names the store read, as for a path, or a pipe
        let p = if s.store.is_some() { parse(s.store.clone())? } else { p };
        let inputs: Vec<PathBuf> = s.store.iter().cloned().collect();
        let result = py.detach(|| -> Result<Collect> {
            match &out {
                Some(o) => {
                    let (out_meta, out_dtype) = p.header(&meta, s.dtype)?;
                    let mut sink = Writer::create_with_compression(Some(o), &out_meta, out_dtype, None, layout, &inputs, compression)?;
                    p.run(&meta, s.dtype, &mut *s.source, &mut sink)?;
                    s.source.end()?;
                    sink.finish()?;
                    Ok(Collect::default())
                }
                None => {
                    let mut sink = Collect::default();
                    p.run(&meta, s.dtype, &mut *s.source, &mut sink)?;
                    s.source.end()?;
                    Ok(sink)
                }
            }
        });
        let collected = result.map_err(err)?;
        return if out.is_some() { Ok(py.None().into_bound(py)) } else { finish(py, collected, is_cube) };
    }
    let mapped = mapped_files(&data)?;
    // samples in the other byte order are converted to this one, so a
    // result is always in native order
    let dt = data.getattr("dtype")?;
    let data = if dt.getattr("byteorder")?.extract::<String>()? == ">" {
        data.call_method1("astype", (dt.call_method1("newbyteorder", ("=",))?,))?
    } else {
        data
    };
    let (bytes, dt, _) = raw_bytes(py, &data)?;
    let dtype = dtype_from(&dt)?;
    let src_bytes = bytes.as_slice()?;
    let result = py.detach(|| -> Result<Collect> {
        let mut source = Bytes::new(src_bytes);
        match &out {
            Some(o) => {
                // every refusal before the output exists, and never a file the data is mapped from
                let (out_meta, out_dtype) = p.header(&meta, dtype)?;
                let mut sink = Writer::create_with_compression(Some(o), &out_meta, out_dtype, None, layout, &mapped, compression)?;
                p.run(&meta, dtype, &mut source, &mut sink)?;
                sink.finish()?;
                Ok(Collect::default())
            }
            None => {
                let mut sink = Collect::default();
                p.run(&meta, dtype, &mut source, &mut sink)?;
                Ok(sink)
            }
        }
    });
    let collected = result.map_err(err)?;
    if out.is_some() { Ok(py.None().into_bound(py)) } else { finish(py, collected, is_cube) }
}

/// What a pipeline collected, as a numpy array of the output's type, in
/// a cube with its header (or bare, for a plain array's chain).
fn finish(py: Python<'_>, c: Collect, as_cube: bool) -> PyResult<Bound<'_, PyAny>> {
    let dtype = c.dtype.ok_or_else(|| PyValueError::new_err("the chain made no output"))?;
    let dt = PyArrayDescr::new(py, numpy_dtype(dtype))?;
    let shape: Vec<usize> = c.meta.counts().into_iter().rev().collect();
    let data = from_bytes(py, c.bytes, &dt, shape)?;
    if !as_cube {
        return Ok(data);
    }
    Ok(Bound::new(py, Cube::make(&data, c.meta)?)?.into_any())
}
