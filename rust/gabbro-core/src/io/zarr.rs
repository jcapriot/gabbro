// a hypercube as one Zarr v3 array: docs/specs/chunkstore-v1.md, read and
// written in rust (zarrs) the way gabbro.io.zarr_store does in python.
//
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The gabbro authors
// Provenance: implements docs/specs/chunkstore-v1.md.

//! The samples are the array, in storage order (axis 1, the fastest, is
//! the last zarr axis). The header is one attribute, `gabbro`: the store
//! version, the axes (axis 1 first, `d` and `o` as shortest-round-trip
//! decimal strings, `n` carried by the shape), the free keys and the
//! history. Chunks are whole traces: the array is cut only along its
//! slowest axis, so a pipeline's blocks read and write whole chunks.
//! Chunks are uncompressed unless a lossless preset is selected.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use num_complex::Complex;
use serde_json::{json, Map, Value};
use rayon::prelude::*;
use zarrs::array::{data_type, ArrayBytes, CodecOptions, Array, ArrayBuilder, DataType, ElementOwned};
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::byte_range::ByteRangeIterator;
use zarrs::storage::{
    Bytes, MaybeBytesIterator, OffsetBytesIterator, ReadableStorageTraits, StorageError, StoreKey, StorePrefix,
    WritableStorageTraits,
};

use crate::axis::Axis;
use crate::io::dtype::Dtype;
use crate::meta::{parse_double, Kv, Meta};
use crate::Value as KeyValue;
use crate::io::{Sink, Source};
use crate::{bail, Error, Result};

/// The attribute holding the header, and the spec version it follows.
pub(crate) const ATTR: &str = "gabbro";
const STORE_VERSION: u64 = 2;

/// Bytes a written chunk aims for: whole traces, cut along the slowest
/// axis only.
pub(crate) const CHUNK_BYTES: usize = 8 << 20;

type Store = LocalStore;

/// zarrs' filesystem store, with whole-key writes made without the fsync
/// it does after each one. The store's files then reach the disk when the
/// system writes them back, as an RSF binary's do; an fsync per chunk made
/// a write about 3x slower than RSF's (a full flush, on macOS).
struct LocalStore {
    fs: FilesystemStore,
    root: PathBuf,
}

impl LocalStore {
    fn new(root: &Path) -> Result<LocalStore> {
        let fs = FilesystemStore::new(root).map_err(|e| zerr(root, e))?;
        Ok(LocalStore { fs, root: root.to_path_buf() })
    }
}

impl ReadableStorageTraits for LocalStore {
    fn get_partial_many<'a>(&'a self, key: &StoreKey, ranges: ByteRangeIterator<'a>) -> std::result::Result<MaybeBytesIterator<'a>, StorageError> {
        self.fs.get_partial_many(key, ranges)
    }

    fn size_key(&self, key: &StoreKey) -> std::result::Result<Option<u64>, StorageError> {
        self.fs.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.fs.supports_get_partial()
    }
}

impl WritableStorageTraits for LocalStore {
    fn set(&self, key: &StoreKey, value: Bytes) -> std::result::Result<(), StorageError> {
        let path = self.root.join(key.as_str());
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        if key.as_str().ends_with("zarr.json") {
            // written whole and renamed over, so a crash mid-write can't
            // leave a torn header
            let tmp = path.with_extension("json.tmp");
            fs::write(&tmp, &value)?;
            fs::rename(&tmp, &path)?;
        } else {
            fs::write(path, &value)?;
        }
        Ok(())
    }

    fn set_partial_many(&self, key: &StoreKey, values: OffsetBytesIterator) -> std::result::Result<(), StorageError> {
        self.fs.set_partial_many(key, values)
    }

    fn erase(&self, key: &StoreKey) -> std::result::Result<(), StorageError> {
        self.fs.erase(key)
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> std::result::Result<(), StorageError> {
        self.fs.erase_prefix(prefix)
    }

    fn supports_set_partial(&self) -> bool {
        false
    }
}

/// The suffix on the last history line of a store a gb run is still
/// writing. `finish` takes it off, so a store that still has it is one
/// whose run died.
pub(crate) const UNFINISHED: &str = " (unfinished)";

/// Refuses a store whose last history line is marked unfinished, quoting
/// the line, so the message says which run died.
pub(crate) fn check_finished(path: &Path, m: &Meta) -> Result<()> {
    match m.history.last() {
        Some(line) if line.ends_with(UNFINISHED) => {
            bail!("{}: the gb run writing it didn't finish ({line})", path.display())
        }
        _ => Ok(()),
    }
}

/// Writes the array's `zarr.json` (the store writes it to a temporary
/// file and renames it over the old one).
fn write_metadata(path: &Path, array: &Array<Store>) -> Result<()> {
    array.store_metadata().map_err(|e| zerr(path, e))
}

/// Chunks read or written per call: one per thread, so the codecs run in
/// parallel.
fn batch() -> u64 {
    rayon::current_num_threads().clamp(1, 32) as u64
}

fn zerr(path: &Path, e: impl std::fmt::Display) -> Error {
    Error::io(format!("{}: {e}", path.display()))
}

/// Whether `path` names a store rather than an RSF file: a directory
/// with a zarr.json, or any path that is not `.rsf` (the native format).
pub fn is_store(path: &Path) -> bool {
    path.join("zarr.json").is_file() || path.extension().is_none_or(|e| e != "rsf")
}

/// A store's element type for samples of `dtype`.
fn data_type(dtype: Dtype) -> DataType {
    match dtype {
        Dtype::I8 => data_type::int8(),
        Dtype::I16 => data_type::int16(),
        Dtype::I32 => data_type::int32(),
        Dtype::I64 => data_type::int64(),
        Dtype::U8 => data_type::uint8(),
        Dtype::U16 => data_type::uint16(),
        Dtype::U32 => data_type::uint32(),
        Dtype::U64 => data_type::uint64(),
        Dtype::F32 => data_type::float32(),
        Dtype::F64 => data_type::float64(),
        Dtype::C32 => data_type::complex64(),
        Dtype::C64 => data_type::complex128(),
    }
}

/// The samples' type of a store's element type, or None for one gabbro
/// doesn't hold (bool, float16, strings and the like).
fn dtype_of(dt: &DataType) -> Option<Dtype> {
    Dtype::ALL.into_iter().find(|&d| data_type(d) == *dt)
}

/// The chunk shape of a store of `shape` (storage order) with `esize`-byte
/// samples: whole rows of the slowest axis, as many as make about
/// `CHUNK_BYTES` (at least one), and every other axis whole.
pub fn chunk_shape(shape: &[u64], esize: usize) -> Vec<u64> {
    let row_bytes = shape[1..].iter().product::<u64>() as usize * esize;
    let rows = (CHUNK_BYTES / row_bytes.max(1)).clamp(1, shape[0].max(1) as usize) as u64;
    std::iter::once(rows).chain(shape[1..].iter().map(|&n| n.max(1))).collect()
}

/// The `gabbro` attribute for a header, as JSON text (for writers outside
/// this crate, zarr-python's among them).
pub fn attribute_json(m: &Meta) -> String {
    attribute(m).to_string()
}

/// The header of a store of `shape` (storage order) whose attributes are
/// the JSON object `attrs`, refused as `ZarrIn::open` refuses it (an
/// attribute that does not parse, a gb run that didn't finish). `path`
/// names the store in messages.
pub fn meta_of_json(path: &Path, shape: &[u64], attrs: &str) -> Result<Meta> {
    let attrs: Map<String, Value> =
        serde_json::from_str(attrs).map_err(|e| Error::new(format!("{}: the attributes are not a JSON object: {e}", path.display())))?;
    let m = meta_of(path, shape, &attrs)?;
    check_finished(path, &m)?;
    Ok(m)
}

/// A float as JSON: a number, or for the values JSON has no number for,
/// the strings zarr uses for them ("NaN", "Infinity", "-Infinity").
fn json_float(v: f64) -> Value {
    if v.is_finite() {
        v.into()
    } else if v.is_nan() {
        "NaN".into()
    } else if v > 0.0 {
        "Infinity".into()
    } else {
        "-Infinity".into()
    }
}

/// A free key's value as JSON: a number or a string.
fn json_value(v: &KeyValue) -> Value {
    match v {
        KeyValue::Int(i) => (*i).into(),
        KeyValue::Float(f) => json_float(*f),
        KeyValue::Str(s) => s.clone().into(),
    }
}

/// The `gabbro` attribute for a header.
pub(crate) fn attribute(m: &Meta) -> Value {
    let axes: Vec<Value> = m
        .axes
        .iter()
        .map(|a| {
            let mut e = Map::new();
            e.insert("d".into(), json_float(a.d));
            e.insert("o".into(), json_float(a.o));
            if let Some(l) = &a.label {
                e.insert("label".into(), l.clone().into());
            }
            if let Some(u) = &a.unit {
                e.insert("unit".into(), u.clone().into());
            }
            Value::Object(e)
        })
        .collect();
    let keys: Map<String, Value> = m.keys.iter().map(|kv| (kv.key.clone(), json_value(&kv.val))).collect();
    json!({ "store": STORE_VERSION, "axes": axes, "keys": keys, "history": m.history })
}

/// The header a store's shape (storage order) and attribute say. A store
/// without the attribute has unit axes; one whose attribute does not
/// parse is refused by name.
pub(crate) fn meta_of(path: &Path, shape: &[u64], attrs: &Map<String, Value>) -> Result<Meta> {
    let counts: Vec<usize> = shape.iter().rev().map(|&n| n as usize).collect();
    let mut m = Meta::of_shape(&counts);
    let Some(a) = attrs.get(ATTR) else { return Ok(m) };
    let bad = |what: &str| Error::new(format!("{}: the {ATTR} attribute {what}", path.display()));
    let num = |v: Option<&Value>, default: f64| -> Result<f64> {
        match v {
            None => Ok(default),
            Some(Value::String(s)) => parse_double(s).ok_or_else(|| bad("has an axis number that does not parse")),
            Some(Value::Number(x)) => x.as_f64().ok_or_else(|| bad("has an axis number that does not parse")),
            Some(_) => Err(bad("has an axis number that is neither a number nor a decimal string")),
        }
    };
    let text = |v: Option<&Value>| -> Result<Option<String>> {
        match v {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(_) => Err(bad("has a label or unit that is not a string")),
        }
    };
    if let Some(axes) = a.get("axes") {
        let axes = axes.as_array().ok_or_else(|| bad("axes is not a list"))?;
        if axes.len() != m.axes.len() {
            return Err(bad(&format!("names {} axes for a {}-axis array", axes.len(), m.axes.len())));
        }
        for (ax, e) in m.axes.iter_mut().zip(axes) {
            let e = e.as_object().ok_or_else(|| bad("has an axis that is not a mapping"))?;
            *ax = Axis { n: ax.n, d: num(e.get("d"), 1.0)?, o: num(e.get("o"), 0.0)?, label: text(e.get("label"))?, unit: text(e.get("unit"))? };
        }
    }
    if let Some(keys) = a.get("keys") {
        let keys = keys.as_object().ok_or_else(|| bad("keys is not a mapping"))?;
        for (k, v) in keys {
            let val = match v {
                Value::String(s) => KeyValue::Str(s.clone()),
                Value::Number(x) => match (x.as_i64(), x.as_f64()) {
                    (Some(i), _) => KeyValue::Int(i),
                    (None, Some(f)) if !x.is_u64() => KeyValue::Float(f),
                    _ => return Err(bad(&format!("key {k} holds an integer past the range of an i64"))),
                },
                _ => return Err(bad("keys hold something other than numbers and strings")),
            };
            m.keys.push(Kv { key: k.clone(), val });
        }
    }
    if let Some(h) = a.get("history") {
        let h = h.as_array().ok_or_else(|| bad("history is not a list of lines"))?;
        m.history = h.iter().map(|l| l.as_str().map(str::to_string)).collect::<Option<_>>().ok_or_else(|| bad("history is not a list of lines"))?;
    }
    Ok(m)
}

/// Host-order bytes of `T` samples, copied out of zarr's typed vector.
fn bytes_of<T: bytemuck::Pod>(v: &[T]) -> &[u8] {
    bytemuck::cast_slice(v)
}

/// A store open for reading: its header, its samples' type, and the
/// samples in order, a run of chunks along the slowest axis at a time.
pub struct ZarrIn {
    pub path: PathBuf,
    pub meta: Meta,
    pub dtype: Dtype,
    array: Array<Store>,
    /// Rows of the slowest axis read so far, and how many a read takes.
    next: u64,
    rows: u64,
    buf: Vec<u8>,
    at: usize,
}

impl ZarrIn {
    pub fn open(path: &Path) -> Result<ZarrIn> {
        if !path.join("zarr.json").is_file() {
            bail!("{} is not a zarr array (no zarr.json)", path.display());
        }
        let store = Arc::new(LocalStore::new(path)?);
        let array = Array::open(store, "/").map_err(|e| zerr(path, e))?;
        let shape = array.shape().to_vec();
        if shape.is_empty() {
            bail!("{}: a 0-axis array is not a hypercube", path.display());
        }
        let Some(dtype) = dtype_of(array.data_type()) else {
            bail!("{}: gabbro holds no {} samples", path.display(), array.data_type());
        };
        let meta = meta_of(path, &shape, array.attributes())?;
        // a chunk never written reads as the fill value, as zarr has it
        check_finished(path, &meta)?;
        let rows = array.chunk_shape(&vec![0; shape.len()]).map_err(|e| zerr(path, e))?[0].get() * batch();
        Ok(ZarrIn { path: path.to_path_buf(), meta, dtype, array, next: 0, rows, buf: Vec::new(), at: 0 })
    }

    /// The next run of rows of the slowest axis (a batch of whole chunks
    /// of it, which zarrs decodes in parallel).
    fn fill(&mut self) -> Result<()> {
        let shape = self.array.shape();
        if self.next >= shape[0] {
            bail!("the input ended early");
        }
        let end = (self.next + self.rows).min(shape[0]);
        let ranges: Vec<std::ops::Range<u64>> =
            std::iter::once(self.next..end).chain(shape[1..].iter().map(|&n| 0..n)).collect();
        fn get<T: ElementOwned + bytemuck::Pod>(a: &Array<Store>, r: &[std::ops::Range<u64>]) -> Result<Vec<u8>> {
            let v: Vec<T> = a.retrieve_array_subset(&r).map_err(|e| Error::io(e.to_string()))?;
            Ok(bytes_of(&v).to_vec())
        }
        let a = &self.array;
        self.buf = match self.dtype {
            Dtype::I8 => get::<i8>(a, &ranges)?,
            Dtype::I16 => get::<i16>(a, &ranges)?,
            Dtype::I32 => get::<i32>(a, &ranges)?,
            Dtype::I64 => get::<i64>(a, &ranges)?,
            Dtype::U8 => get::<u8>(a, &ranges)?,
            Dtype::U16 => get::<u16>(a, &ranges)?,
            Dtype::U32 => get::<u32>(a, &ranges)?,
            Dtype::U64 => get::<u64>(a, &ranges)?,
            Dtype::F32 => get::<f32>(a, &ranges)?,
            Dtype::F64 => get::<f64>(a, &ranges)?,
            Dtype::C32 => get::<Complex<f32>>(a, &ranges)?,
            Dtype::C64 => get::<Complex<f64>>(a, &ranges)?,
        };
        self.at = 0;
        self.next = end;
        Ok(())
    }
}

impl Source for ZarrIn {
    fn read(&mut self, mut out: &mut [u8]) -> Result<()> {
        while !out.is_empty() {
            if self.at == self.buf.len() {
                self.fill()?;
            }
            let k = out.len().min(self.buf.len() - self.at);
            out[..k].copy_from_slice(&self.buf[self.at..self.at + k]);
            self.at += k;
            out = &mut out[k..];
        }
        Ok(())
    }
}

/// Lossless Zarr v3 output presets. Readers use the array's codec metadata.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Compression {
    #[default]
    None,
    Portable,
    Fast,
    Compact,
    Pcodec,
}

impl std::str::FromStr for Compression {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "none" => Ok(Self::None),
            "portable" => Ok(Self::Portable),
            "fast" => Ok(Self::Fast),
            "compact" => Ok(Self::Compact),
            "pcodec" => Ok(Self::Pcodec),
            _ => Err(format!("unknown compression '{s}', expected none, portable, fast, compact or pcodec")),
        }
    }
}

impl Compression {
    fn configure(self, builder: &mut ArrayBuilder, dtype: Dtype, path: &Path) -> Result<()> {
        use zarrs::array::codec::{BloscCodec, BloscCompressor, BloscShuffleMode, PcodecCodec, PcodecCodecConfiguration, ZstdCodec};
        match self {
            Self::None => {}
            Self::Portable => {
                builder.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(1, false))]);
            }
            Self::Fast | Self::Compact => {
                let (codec, shuffle) = if self == Self::Fast {
                    (BloscCompressor::LZ4, BloscShuffleMode::BitShuffle)
                } else {
                    (BloscCompressor::Zstd, BloscShuffleMode::Shuffle)
                };
                let blosc = BloscCodec::new(codec, 3u8.try_into().unwrap(), None, shuffle, Some(dtype.size()))
                    .map_err(|e| zerr(path, e))?;
                builder.bytes_to_bytes_codecs(vec![Arc::new(blosc)]);
            }
            Self::Pcodec => {
                if dtype.size() == 1 || dtype.is_complex() {
                    bail!("pcodec requires real samples at least 16 bits wide, got {dtype}");
                }
                // Pcodec serializes the typed array directly, with level 8 and automatic prediction.
                let codec = PcodecCodec::new_with_configuration(&PcodecCodecConfiguration::default())
                    .map_err(|e| zerr(path, e))?;
                builder.array_to_bytes_codec(Arc::new(codec));
            }
        }
        Ok(())
    }
}

/// A store open for writing. The array is made when the header comes
/// (`Sink::start`), then filled a chunk of whole traces at a time.
/// Dropped without `finish`, the store is removed.
pub struct ZarrOut {
    compression: Compression,
    path: PathBuf,
    state: Option<Writing>,
    done: bool,
}

struct Writing {
    array: Array<Store>,
    /// The header as it reads once finished (without the unfinished mark).
    meta: Meta,
    /// Rows of the slowest axis written, per chunk, and bytes per row.
    next: u64,
    rows: u64,
    row_bytes: usize,
    pending: Vec<u8>,
}

impl ZarrOut {
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    /// A store to be written at `path`: refused when `path` exists and is
    /// not a zarr array (somebody's data); an existing store is replaced
    /// whole when the header comes.
    pub fn create(path: &Path, inputs: &[PathBuf]) -> Result<ZarrOut> {
        if path.exists() && !path.join("zarr.json").is_file() {
            bail!("{} exists and is not a zarr array; refusing to replace it", path.display());
        }
        // the store itself, or one holding an input (a group around the array read)
        let holds = |i: &PathBuf| match (fs::canonicalize(i), fs::canonicalize(path)) {
            (Ok(i), Ok(o)) => i.starts_with(o),
            _ => false,
        };
        if inputs.iter().any(|i| same_file::is_same_file(i, path).unwrap_or(false) || holds(i)) {
            bail!("'{}' is also an input; a tool cannot read and overwrite one store. write to another name, then mv", path.display());
        }
        Ok(ZarrOut { compression: Compression::None, path: path.to_path_buf(), state: None, done: false })
    }

    /// Write `bytes`, whole rows of the slowest axis, after those written:
    /// whole chunks straight from the slice, in parallel, and a short last
    /// chunk through a subset write. Every chunk is stored, zeros too (by
    /// default zarr leaves out a chunk of fill values, which reads back the
    /// same, but a store gb wrote then has every chunk on disk).
    fn flush_rows(w: &mut Writing, bytes: &[u8]) -> Result<()> {
        let n = (bytes.len() / w.row_bytes.max(1)) as u64;
        let opts = CodecOptions::default().with_store_empty_chunks(true);
        let ioerr = |e: zarrs::array::ArrayError| Error::io(e.to_string());
        let chunk_bytes = w.rows as usize * w.row_bytes;
        let (whole, rest) = if w.next.is_multiple_of(w.rows) {
            bytes.split_at(bytes.len() / chunk_bytes * chunk_bytes)
        } else {
            bytes.split_at(0)
        };
        let first = w.next / w.rows;
        let a = &w.array;
        let tail = vec![0u64; a.shape().len() - 1];
        whole.par_chunks(chunk_bytes).enumerate().try_for_each(|(i, c)| {
            let idx: Vec<u64> = std::iter::once(first + i as u64).chain(tail.iter().copied()).collect();
            a.store_chunk_opt(&idx, ArrayBytes::new_flen(c), &opts).map_err(ioerr)
        })?;
        if !rest.is_empty() {
            let from = w.next + (whole.len() / w.row_bytes) as u64;
            let ranges: Vec<std::ops::Range<u64>> =
                std::iter::once(from..w.next + n).chain(a.shape()[1..].iter().map(|&k| 0..k)).collect();
            a.store_array_subset_opt(&ranges, ArrayBytes::new_flen(rest), &opts).map_err(ioerr)?;
        }
        w.next += n;
        Ok(())
    }

    /// Write what is left and keep the store.
    pub fn finish(mut self) -> Result<()> {
        if let Some(w) = &mut self.state {
            let rest = std::mem::take(&mut w.pending);
            if !rest.is_empty() {
                Self::flush_rows(w, &rest)?;
            }
            if w.next != w.array.shape()[0] {
                bail!("{}: {} of {} rows written", self.path.display(), w.next, w.array.shape()[0]);
            }
            // every row is in: the header loses its unfinished mark
            w.array.attributes_mut().insert(ATTR.into(), attribute(&w.meta));
            write_metadata(&self.path, &w.array)?;
        } else {
            bail!("{}: no header was written", self.path.display());
        }
        self.done = true;
        Ok(())
    }
}

impl Sink for ZarrOut {
    fn start(&mut self, m: &Meta, dtype: Dtype) -> Result<()> {
        if m.axes.is_empty() {
            bail!("a store needs at least one axis");
        }
        let shape: Vec<u64> = m.counts().iter().rev().map(|&n| n as u64).collect();
        let row_bytes = shape[1..].iter().product::<u64>() as usize * dtype.size();
        let chunk = chunk_shape(&shape, dtype.size());
        let rows = chunk[0];
        let fill: zarrs::array::FillValue = match dtype {
            Dtype::I8 => 0i8.into(),
            Dtype::I16 => 0i16.into(),
            Dtype::I32 => 0i32.into(),
            Dtype::I64 => 0i64.into(),
            Dtype::U8 => 0u8.into(),
            Dtype::U16 => 0u16.into(),
            Dtype::U32 => 0u32.into(),
            Dtype::U64 => 0u64.into(),
            Dtype::F32 => 0.0f32.into(),
            Dtype::F64 => 0.0f64.into(),
            Dtype::C32 => Complex::new(0.0f32, 0.0).into(),
            Dtype::C64 => Complex::new(0.0f64, 0.0).into(),
        };
        let mut builder = ArrayBuilder::new(shape, chunk, data_type(dtype), fill);
        self.compression.configure(&mut builder, dtype, &self.path)?;
        // a store is replaced whole: stale chunks of another shape must not survive
        if self.path.exists() {
            fs::remove_dir_all(&self.path).map_err(|e| zerr(&self.path, e))?;
        }
        fs::create_dir_all(&self.path).map_err(|e| zerr(&self.path, e))?;
        let store = Arc::new(LocalStore::new(&self.path)?);
        // marked unfinished until `finish`, so a reader can tell a run
        // that died from a store with chunks never written
        // (a header with no history gets a line of its own for the mark)
        let mut marked = m.clone();
        match marked.history.last_mut() {
            Some(last) => last.push_str(UNFINISHED),
            None => marked.history.push(format!("# a write{UNFINISHED}")),
        }
        let mut attrs = Map::new();
        attrs.insert(ATTR.into(), attribute(&marked));
        let array = builder
            .attributes(attrs)
            .build(store, "/")
            .map_err(|e| zerr(&self.path, e))?;
        array.store_metadata().map_err(|e| zerr(&self.path, e))?;
        self.state = Some(Writing { array, meta: m.clone(), next: 0, rows, row_bytes, pending: Vec::new() });
        Ok(())
    }

    fn write(&mut self, bytes: &[u8]) -> Result<()> {
        let Some(w) = &mut self.state else { bail!("{}: samples before the header", self.path.display()) };
        // a batch of chunks at a time, which zarrs encodes in parallel,
        // straight from `bytes` where whole batches lie; only the rows of
        // a batch not yet complete wait in `pending`
        let batch_bytes = (w.rows * batch()) as usize * w.row_bytes;
        let mut bytes = bytes;
        if !w.pending.is_empty() {
            let k = (batch_bytes - w.pending.len()).min(bytes.len());
            w.pending.extend_from_slice(&bytes[..k]);
            bytes = &bytes[k..];
            if w.pending.len() < batch_bytes {
                return Ok(());
            }
            let full = std::mem::take(&mut w.pending);
            Self::flush_rows(w, &full)?;
        }
        while bytes.len() >= batch_bytes {
            let (head, rest) = bytes.split_at(batch_bytes);
            Self::flush_rows(w, head)?;
            bytes = rest;
        }
        w.pending.extend_from_slice(bytes);
        Ok(())
    }
}

impl Drop for ZarrOut {
    fn drop(&mut self) {
        if !self.done && self.state.is_some() {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh path for a store, under the system's temporary directory.
    fn store_path(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gabbro-zarr-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn meta() -> Meta {
        let mut m = Meta::of_shape(&[4, 3]);
        m.history = vec!["# window 0.1 < in.rsf".into()];
        m
    }

    #[test]
    fn a_killed_run_leaves_a_store_the_reader_refuses() {
        let p = store_path("killed");
        let mut out = ZarrOut::create(&p, &[]).unwrap();
        out.start(&meta(), Dtype::F32).unwrap();
        out.write(bytemuck::cast_slice(&[1.0f32; 4])).unwrap();
        // no Drop cleanup, as a hard kill leaves it
        std::mem::forget(out);
        let e = ZarrIn::open(&p).err().expect("an unfinished store is refused");
        assert!(e.message().contains("didn't finish") && e.message().contains("(unfinished)"), "{}", e.message());
        let _ = fs::remove_dir_all(&p);
    }

    #[test]
    fn a_killed_run_with_no_history_is_refused_too() {
        let p = store_path("killed_bare");
        let mut out = ZarrOut::create(&p, &[]).unwrap();
        out.start(&Meta::of_shape(&[4, 3]), Dtype::F32).unwrap();
        out.write(bytemuck::cast_slice(&[1.0f32; 4])).unwrap();
        std::mem::forget(out);
        let e = ZarrIn::open(&p).err().expect("an unfinished store is refused");
        assert!(e.message().contains("didn't finish"), "{}", e.message());
        let _ = fs::remove_dir_all(&p);
    }

    #[test]
    fn a_finished_bare_store_has_no_history() {
        let p = store_path("finished_bare");
        let mut out = ZarrOut::create(&p, &[]).unwrap();
        out.start(&Meta::of_shape(&[4, 3]), Dtype::F32).unwrap();
        out.write(bytemuck::cast_slice(&[1.0f32; 12])).unwrap();
        out.finish().unwrap();
        assert!(ZarrIn::open(&p).unwrap().meta.history.is_empty());
        let _ = fs::remove_dir_all(&p);
    }

    #[test]
    fn an_output_holding_an_input_is_refused() {
        let p = store_path("holder");
        fs::create_dir_all(p.join("a")).unwrap();
        fs::write(p.join("zarr.json"), "{}").unwrap();
        fs::write(p.join("a").join("zarr.json"), "{}").unwrap();
        let e = ZarrOut::create(&p, &[p.join("a")]).err().expect("refused");
        assert!(e.message().contains("also an input"), "{}", e.message());
        let _ = fs::remove_dir_all(&p);
    }

    #[test]
    fn a_finished_store_has_no_mark() {
        let p = store_path("finished");
        let mut out = ZarrOut::create(&p, &[]).unwrap();
        out.start(&meta(), Dtype::F32).unwrap();
        out.write(bytemuck::cast_slice(&[1.0f32; 12])).unwrap();
        out.finish().unwrap();
        let back = ZarrIn::open(&p).unwrap();
        assert_eq!(back.meta.history, meta().history);
        assert!(!p.join("zarr.json.tmp").exists());
        let _ = fs::remove_dir_all(&p);
    }

    #[test]
    fn axis_numbers_and_keys_are_native_json_and_read_back_exactly() {
        let mut m = Meta::of_shape(&[3, 2]);
        m.axes[0].d = 0.1 + 0.2;
        m.axes[0].o = f64::NAN;
        m.axes[1].d = 1e-300;
        m.set("line", 7i64).unwrap();
        m.set("scale", 2.0).unwrap();
        m.set("survey", "41").unwrap();
        let a = attribute(&m);
        assert_eq!(a["axes"][0]["d"], json!(0.30000000000000004));
        assert_eq!(a["axes"][0]["o"], json!("NaN"));
        assert_eq!(a["keys"], json!({"line": 7, "scale": 2.0, "survey": "41"}));
        let attrs = Map::from_iter([(ATTR.to_string(), a)]);
        let back = meta_of(Path::new("x"), &[2, 3], &attrs).unwrap();
        assert_eq!(back.axes[0].d.to_bits(), m.axes[0].d.to_bits());
        assert!(back.axes[0].o.is_nan());
        assert_eq!(back.axes[1].d, 1e-300);
        assert_eq!(back.keys, m.keys);
    }

    #[test]
    fn a_store_with_decimal_strings_still_reads() {
        let a = json!({"axes": [{"d": "0.004", "o": "0"}], "keys": {"survey": "north"}});
        let attrs = Map::from_iter([(ATTR.to_string(), a)]);
        let m = meta_of(Path::new("x"), &[5], &attrs).unwrap();
        assert_eq!(m.axes[0].d, 0.004);
        assert_eq!(m.get("survey"), Some(&KeyValue::Str("north".into())));
    }
}
