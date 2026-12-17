// what every tool shares: where its files are, how its output is laid out,
// and the history line it stamps.
//
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The gabbro authors
// Provenance: original work, after gbcli_input, gbcli_output and gbcli_stamp
// in src/cli/gbcli.c.

use std::path::{Path, PathBuf};

use clap::parser::ValueSource;
use clap::{ArgMatches, FromArgMatches};
use gabbro_core::io::{Container, Reader, Writer};
use gabbro_core::pipeline::{self, Pipeline, Step};
use gabbro_core::{bail, Dtype, Error, Layout, Meta, Result, VERSION};

/// Arguments that route files or place bytes, never stamped.
const ROUTING: &[&str] = &["files", "out", "o", "format", "compression", "rsf_reldatapath", "rsf_absdatapath", "verbose"];

/// What an output is written as (`--format`).
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutFormat {
    /// a Zarr v3 store (a directory)
    Zarr,
    /// an Arrow IPC stream
    Arrow,
    /// an RSF header and its binary
    Rsf,
}

/// The options every tool takes (flattened into each tool's arguments).
#[derive(clap::Args, Debug, Clone, Default)]
pub struct Common {
    /// the input, then the output; '-' or absent means stdin and stdout
    #[arg(value_name = "FILE")]
    pub files: Vec<PathBuf>,
    /// write to this file instead of the last positional or stdout
    #[arg(long, value_name = "FILE", help_heading = "Output")]
    pub out: Option<PathBuf>,
    /// --out=FILE, as -o FILE (the one option whose value may follow as the
    /// next word, as -o has it everywhere)
    #[arg(short = 'o', value_name = "FILE", conflicts_with = "out", help_heading = "Output")]
    pub o: Option<PathBuf>,
    /// the output's format, whatever its name says (the only way to pick
    /// one for '-'). Without it: a store, unless the name ends in .rsf or
    /// .arrows, and on stdout an arrow stream
    #[arg(long, value_enum, value_name = "FORMAT", help_heading = "Output")]
    pub format: Option<OutFormat>,
    /// lossless Zarr compression: none (default), portable, fast, compact or pcodec
    #[arg(long, value_name = "PRESET", help_heading = "Output")]
    pub compression: Option<gabbro_core::io::zarr::Compression>,
    /// an RSF output's samples in a file of their own at DIR/<name>@, DIR
    /// relative to the header (beside it when no DIR is given), and in= that
    /// relative path, so the two move together. Without this or
    /// --rsf-absdatapath an RSF output is packed: the samples follow the
    /// header in the same file
    #[arg(long, value_name = "DIR", num_args = 0..=1, require_equals = true, default_missing_value = ".",
          conflicts_with = "rsf_absdatapath", help_heading = "Output")]
    pub rsf_reldatapath: Option<PathBuf>,
    /// an RSF output's samples in a file of their own under DIR, in a mirror
    /// of the header's directory, and in= its absolute path. Without a DIR:
    /// gabbro/rsf in the user's cache directory
    #[arg(long, value_name = "DIR", num_args = 0..=1, require_equals = true, help_heading = "Output")]
    pub rsf_absdatapath: Option<Option<PathBuf>>,
    /// say more
    #[arg(short, long)]
    pub verbose: bool,
}

impl Common {
    pub fn layout(&self) -> Layout {
        match (&self.rsf_reldatapath, &self.rsf_absdatapath) {
            (Some(dir), _) => Layout::Relative(dir.clone()),
            (None, Some(root)) => Layout::Absolute(root.clone()),
            (None, None) => Layout::Auto,
        }
    }

    /// The container `--format` names, if any.
    pub fn container(&self) -> Option<Container> {
        self.format.map(|f| match f {
            OutFormat::Zarr => Container::Zarr,
            OutFormat::Arrow => Container::Arrow,
            OutFormat::Rsf => Container::Rsf,
        })
    }

    /// The output `path` (stdout for None) for a cube `meta` describes
    /// with samples of `dtype`, as these options say.
    pub fn writer(&self, path: Option<&Path>, meta: &Meta, dtype: Dtype, inputs: &[PathBuf]) -> Result<Writer> {
        Writer::create_with_compression(path, meta, dtype, self.container(), self.layout(), inputs, self.compression)
    }

    /// `n` inputs and the output: the positionals in order, `--out`
    /// taking the output's place. None stands for stdin or stdout.
    pub fn files(&self, n: usize) -> Result<(Vec<Option<PathBuf>>, Option<PathBuf>)> {
        let pos = &self.files;
        let out = self.out.as_ref().or(self.o.as_ref());
        let max = if out.is_some() { n } else { n + 1 };
        if pos.len() > max {
            let read = if n == 1 { "one input is read".to_string() } else { format!("{n} inputs are read") };
            let why = if out.is_some() {
                format!("the output is named by --out (or -o), so every file is an input, and {read}")
            } else {
                format!("{read} and one output written")
            };
            bail!("'{}' is one file too many: {why}", pos[max].display());
        }
        let mut inputs: Vec<Option<PathBuf>> = (0..n).map(|i| pos.get(i).and_then(|p| dash(p))).collect();
        if n > 1 && pos.len() < n {
            bail!("expected {n} inputs, got {}", pos.len());
        }
        if n == 1 && pos.is_empty() {
            inputs = vec![None];
        }
        let output = match out {
            Some(o) => dash(o),
            None => pos.get(n).and_then(|p| dash(p)),
        };
        if let Some(o) = &output
            && inputs.iter().flatten().any(|i| same_file(i, o))
        {
            bail!(
                "output '{}' is also an input; a tool cannot read and overwrite one file. write to another \
                 name, then mv",
                o.display()
            );
        }
        Ok((inputs, output))
    }
}

/// A tool's typed arguments from its matches (which the history stamp
/// also reads, for the order the options were given in).
pub fn parse<T: FromArgMatches>(m: &ArgMatches) -> Result<T> {
    T::from_arg_matches(m).map_err(|e| Error::new(e.to_string()))
}

/// A per-axis value, `AXIS=VALUE` with AXIS counted from 1 (window's
/// `--n=1=256`, smooth's `--rect=2=5`): clap's value parser for it.
pub fn axis_value<T: std::str::FromStr>(s: &str) -> std::result::Result<(usize, T), String> {
    let (ax, v) = s.split_once('=').ok_or_else(|| format!("'{s}' is not AXIS=VALUE (e.g. 1=256)"))?;
    let ax: usize = ax.trim().parse().map_err(|_| format!("'{ax}' is not an axis number"))?;
    if ax == 0 {
        return Err("axes count from 1".to_string());
    }
    let v = v.trim().parse().map_err(|_| format!("'{v}' is not a value for axis {ax}"))?;
    Ok((ax, v))
}

/// clap's value parser for a count: at least `min`, so a negative one says
/// the range it is outside instead of that a digit is invalid.
pub fn count(min: i64) -> clap::builder::RangedI64ValueParser<usize> {
    clap::builder::RangedI64ValueParser::new().range(min..)
}

/// Per-axis values as one entry per axis (None where not given),
/// refusing an axis given twice for the same option.
pub fn by_axis<T: Copy>(name: &str, given: &[(usize, T)]) -> Result<Vec<Option<T>>> {
    let mut out = vec![None; given.iter().map(|&(ax, _)| ax).max().unwrap_or(0)];
    for &(ax, v) in given {
        if out[ax - 1].replace(v).is_some() {
            bail!("--{name} names axis {ax} twice");
        }
    }
    Ok(out)
}

fn dash(p: &Path) -> Option<PathBuf> {
    (p != Path::new("-")).then(|| p.to_path_buf())
}

fn same_file(a: &Path, b: &Path) -> bool {
    a == b
        || match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
            (Ok(x), Ok(y)) => x == y,
            _ => false,
        }
}

/// The history line: "# <tool> <version> <key>:<value> ... < <inputs>",
/// parameters in the order given, floats as the header carries them, and
/// nothing from a clock or the environment.
pub fn stamp(tool: &str, m: &ArgMatches, inputs: &[Option<PathBuf>]) -> String {
    let sane = |s: &str| s.replace('=', ":").replace(['\n', '\r', '\t', '\x0c'], " ");
    let mut given: Vec<(usize, String)> = m
        .ids()
        .filter(|id| !ROUTING.contains(&id.as_str()))
        .filter(|id| m.value_source(id.as_str()) == Some(ValueSource::CommandLine))
        .filter_map(|id| {
            let id = id.as_str();
            let at = m.index_of(id)?;
            let val = if let Ok(Some(v)) = m.try_get_one::<f64>(id) {
                v.to_string()
            } else if let Ok(Some(v)) = m.try_get_one::<bool>(id) {
                (if *v { "y" } else { "n" }).to_string()
            } else {
                m.get_raw(id)?.map(|v| v.to_string_lossy().into_owned()).collect::<Vec<_>>().join(",")
            };
            Some((at, format!("{}:{}", sane(id), sane(&val))))
        })
        .collect();
    given.sort();
    let mut s = format!("# {tool} {VERSION}");
    for (_, kv) in given {
        s.push(' ');
        s.push_str(&kv);
    }
    if !inputs.is_empty() {
        s.push_str(" <");
        for i in inputs {
            s.push(' ');
            s.push_str(&i.as_ref().map(|p| sane(&p.to_string_lossy())).unwrap_or_else(|| "-".into()));
        }
    }
    s
}

/// Bytes a tool may hold from --mem in gigabytes, if given.
pub fn mem_bytes(mem: Option<f64>) -> Result<Option<u64>> {
    match mem {
        Some(gb) if gb.is_nan() || gb <= 0.0 => bail!("--mem={gb} must be positive, in gigabytes"),
        Some(gb) => Ok(Some((gb * 1073741824.0) as u64)),
        None => Ok(None),
    }
}

/// Run `pipeline` from this call's input to its output: every step is
/// started (and every refusal made) before the output exists. `mem` is
/// --mem, for the tools that hold a whole cube (smooth, chain).
pub fn run_pipeline(tool: &str, common: &Common, mem: Option<f64>, mut pipeline: Pipeline) -> Result<()> {
    let (inputs, output) = common.files(1)?;
    if let Some(bytes) = mem_bytes(mem)? {
        pipeline.budget(bytes);
    }
    let mut inp = Reader::open(inputs[0].as_deref())?;
    // said by the step that read it, which in a chain is the first
    let reader = pipeline.first_name().unwrap_or(tool);
    for note in inp.notes() {
        eprintln!("{reader}: {note}");
    }
    let (out_meta, out_dtype) = pipeline.header(&inp.meta(), inp.dtype())?;
    let mut out = common.writer(output.as_deref(), &out_meta, out_dtype, &inp.files())?;
    if let Some(note) = out.note() {
        eprintln!("{tool}: {note}");
    }
    pipeline::run_files(&pipeline, &mut inp, &mut out)?;
    out.finish()
}

/// Run one tool as a pipeline of one step, stamped as the tool.
pub fn run_step(tool: &str, m: &ArgMatches, common: &Common, mem: Option<f64>, step: Step) -> Result<()> {
    let (inputs, _) = common.files(1)?;
    let mut p = Pipeline::new();
    p.push(tool, step, stamp(tool, m, &inputs));
    run_pipeline(tool, common, mem, p)
}
