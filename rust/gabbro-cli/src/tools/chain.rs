// gb chain: several tools run as one pipeline, in one process, fusing the
// steps that work on whole traces.
//
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The gabbro authors
// Provenance: original work.

use std::path::PathBuf;

use clap::parser::ValueSource;
use clap::ArgMatches;
use gabbro_core::pipeline::{Pipeline, Step};
use gabbro_core::{bail, Error, Result};

use crate::cli;
use crate::tools::find;

/// Run several tools as one pipeline, in one process
#[derive(clap::Parser)]
#[command(
    name = "chain",
    allow_negative_numbers = true,
    long_about = "gb chain in.rsf out.rsf -- bandpass --flo=5 --fhi=60 : window --n=1=256 : fft1 does what the three \
                  tools piped together do, in one pass: each block of traces is read once and goes through every \
                  step that works on whole traces (bandpass, fft1, window, smooth along axis 1) before it is \
                  written, so no intermediate file or pipe exists. A step that needs the whole cube (transp, smooth \
                  along a slower axis) holds what reaches it in memory. Each step takes the tool's own options and \
                  adds its history line; the files are the chain's, not the steps'."
)]
pub struct Args {
    /// gigabytes a step that needs the whole cube may hold [default: 70 percent of the tightest of the
    /// cgroup, SLURM, and node limits]
    #[arg(long)]
    pub mem: Option<f64>,
    #[command(flatten)]
    pub common: cli::Common,
    /// the steps, after the files and a --
    #[arg(last = true, required = true, allow_hyphen_values = true, value_name = "TOOL OPTIONS : TOOL OPTIONS ...")]
    pub steps: Vec<String>,
}

/// Options a step would take as a tool that belong to the chain as a
/// whole: where the files are and go, how the output is laid out, and the
/// memory whole steps may hold. A step that names one is refused, since
/// only the chain's own would take effect.
const CHAIN_OPTIONS: &[(&str, &str)] = &[
    ("files", "the files are the chain's"),
    ("out", "--out is the chain's"),
    ("o", "-o is the chain's"),
    ("compression", "--compression is the chain's"),
    ("format", "--format is the chain's"),
    ("rsf_reldatapath", "--rsf-reldatapath is the chain's"),
    ("rsf_absdatapath", "--rsf-absdatapath is the chain's"),
    ("verbose", "--verbose is the chain's"),
    ("mem", "--mem is the chain's"),
];

/// The steps of a chain, from tool names and their options separated by
/// `:` tokens, each parsed by the tool's own command. `inputs` are the
/// chain's, for the history: the first step is stamped reading them and
/// the rest reading a pipe, as the same tools piped together are.
pub fn parse<S: AsRef<str>>(words: &[S], inputs: &[Option<PathBuf>]) -> Result<Pipeline> {
    let mut p = Pipeline::new();
    p.name_steps();
    let words: Vec<&str> = words.iter().map(AsRef::as_ref).collect();
    for (i, seg) in words.split(|w| *w == ":").enumerate() {
        let Some(&name) = seg.first() else { bail!("an empty step (two ':' in a row, or one at an end)") };
        let tool = find(name).ok_or_else(|| Error::new(format!("no tool named '{name}'")))?;
        let Some(step_of) = tool.step else { bail!("{name} cannot be a step") };
        let m = tool.cli().try_get_matches_from(seg).map_err(|e| Error::new(format!("{name}: {e}")))?;
        let given = |id: &str| m.try_contains_id(id).unwrap_or(false) && m.value_source(id) == Some(ValueSource::CommandLine);
        if let Some((_, what)) = CHAIN_OPTIONS.iter().find(|(id, _)| given(id)) {
            bail!("{name}: {what}, given before the --, not a step's");
        }
        let step: Step = step_of(&m).map_err(|e| Error::new(format!("{name}: {e}")))?;
        let read = if i == 0 { inputs.to_vec() } else { vec![None] };
        p.push(name, step, cli::stamp(name, &m, &read));
    }
    Ok(p)
}

pub fn run(m: &ArgMatches) -> Result<()> {
    let a: Args = cli::parse(m)?;
    let (inputs, _) = a.common.files(1)?;
    cli::run_pipeline("chain", &a.common, a.mem, parse(&a.steps, &inputs)?)
}
