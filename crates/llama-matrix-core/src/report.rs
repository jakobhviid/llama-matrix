//! Typed `--json` report shapes: the single source of truth for every verb's
//! machine-readable document. A verb fills one of these and the CLI emits it with
//! `serde_json::to_string`, while the human view is rendered from the same typed
//! data - so the two can never drift (the collect/render split, see
//! ../../CLI-PATTERNS.md and DECISIONS.md D16). This replaces per-verb hand-built
//! `serde_json::json!({...})` documents, which shared no type and nothing guarded.

use serde::Serialize;

use crate::build::MatrixPlan;

/// A bare `{ "status": ... }` document (e.g. `drift` / `measure` with nothing yet).
#[derive(Serialize)]
pub struct Status {
    pub status: &'static str,
}

/// `build` with no `--apply`/`--out`: the plan a bare `build` would print.
#[derive(Serialize)]
pub struct BuildPreview {
    pub router: &'static str,
    pub budget: f64,
    pub ceiling: f64,
    pub packs: usize,
    pub heavies: usize,
    pub sets: usize,
    pub excluded: Vec<String>,
    /// Models packed from a footprint whose allocation was never confirmed, so the
    /// sets containing them may not fit (SPEC §7.2). Machine-readable because the
    /// default `on_unconfirmed = "warn"` still emits them.
    pub unconfirmed: Vec<String>,
    /// The host-RAM ceiling each set was checked against, when the box could report
    /// one; `null` means the host dimension was not checked (SPEC §7.4).
    pub host_ceiling: Option<f64>,
    /// Sets whose host cost is over that ceiling, each broken down into the baseline,
    /// the measured part, the prompt caches and the heaviest members - so a consumer
    /// can see *why* without re-joining expressions to the store by hand.
    pub host_over: Vec<crate::build::HostOver>,
    /// What those sets have in common, which is the actionable part when there are
    /// hundreds: a shared cache-holder count, and the models present in every one.
    pub host_over_shape: Option<crate::build::HostOverShape>,
    /// The largest uniform `-cram` (GB) that would bring them all under it, when one
    /// exists. `null` with a non-empty `host_over` means no `-cram` can: the overrun
    /// is in measured memory, not in the prompt caches.
    pub host_cram_gb: Option<f64>,
    /// The per-set cardinality caps in force and how close the block came to them;
    /// `null` when neither is set.
    pub caps: Option<crate::build::SetCaps>,
    /// Models this box has already measured at a smaller footprint under other flags.
    pub cheaper: Vec<crate::build::Cheaper>,
    pub warnings: Vec<String>,
}

impl BuildPreview {
    /// The `--json` view of a freshly built plan.
    pub fn of(plan: &MatrixPlan) -> Self {
        Self {
            router: "matrix",
            budget: plan.budget,
            ceiling: plan.ceiling,
            packs: plan.n_packs,
            heavies: plan.n_heavies,
            sets: plan.sets.len(),
            excluded: plan.excluded.clone(),
            unconfirmed: plan.unconfirmed.clone(),
            host_ceiling: plan.host_ceiling,
            host_over: plan.host_over.clone(),
            host_over_shape: plan.host_over_shape.clone(),
            host_cram_gb: plan.host_cram_gb,
            caps: plan.caps,
            cheaper: plan.cheaper.clone(),
            warnings: plan.warnings.clone(),
        }
    }
}

/// `build` with no `--apply`/`--out` under `router = "capacity"`: the pools and what
/// each model is charged.
#[derive(Serialize)]
pub struct CapacityPreview {
    pub router: &'static str,
    pub budget: f64,
    pub ceiling: f64,
    pub pools: indexmap::IndexMap<String, i64>,
    pub models: indexmap::IndexMap<String, crate::capacity::ModelCapacity>,
    pub aux: Vec<String>,
    pub aux_gpu_gb: f64,
    pub aux_host_gb: f64,
    /// Host RAM held out of the `ram` pool for what a full `gpu` pool takes beyond
    /// dedicated VRAM (0 without a VRAM/GTT split).
    pub gtt_spill_gb: f64,
    /// Models charged every pool in full, so they only ever run alone.
    pub alone: Vec<String>,
    pub unconfirmed: Vec<String>,
    pub host_ceiling: Option<f64>,
    pub host_skipped: Option<String>,
    pub cheaper: Vec<crate::build::Cheaper>,
    pub warnings: Vec<String>,
}

impl CapacityPreview {
    pub fn of(plan: &crate::capacity::CapacityPlan) -> Self {
        Self {
            router: "capacity",
            budget: plan.budget,
            ceiling: plan.ceiling,
            pools: plan.pools.clone(),
            models: plan.models.clone(),
            aux: plan.aux.clone(),
            aux_gpu_gb: plan.aux_gpu_gb,
            aux_host_gb: plan.aux_host_gb,
            gtt_spill_gb: plan.gtt_spill_gb,
            alone: plan.alone.clone(),
            unconfirmed: plan.unconfirmed.clone(),
            host_ceiling: plan.host_ceiling,
            host_skipped: plan.host_skipped.clone(),
            cheaper: plan.cheaper.clone(),
            warnings: plan.warnings.clone(),
        }
    }
}

/// `build --apply`: what the write did.
#[derive(Serialize)]
pub struct BuildApplied {
    pub applied: bool,
    pub router: &'static str,
    pub backup: String,
    pub verified: bool,
    pub note: String,
    /// The running llama-swap's release number, when it could be read.
    pub llama_swap_version: Option<u32>,
    /// Legacy top-level keys the write removed (`matrix`, `groups`).
    pub removed_legacy: Vec<String>,
    /// How many models carry generated keys (capacity), or sets were declared (matrix).
    pub models: usize,
    pub sets: usize,
    /// Planned from a footprint whose allocation was never confirmed.
    pub unconfirmed: Vec<String>,
}

/// `build --out FILE`: where the preview was written.
#[derive(Serialize)]
pub struct BuildWrote {
    pub wrote: String,
    pub router: &'static str,
    pub models: usize,
    pub sets: usize,
}

/// `drift`: the live routing vs a fresh build, entry by entry.
#[derive(Serialize)]
pub struct Drift {
    pub in_sync: bool,
    pub router: &'static str,
    /// Does the live config carry any routing this tool writes?
    pub has_routing: bool,
    /// Does it carry a legacy top-level `matrix:` that the next apply migrates?
    pub legacy_matrix: bool,
    pub changes: Vec<crate::drift::Change>,
    /// Models the live capacity router charges nothing, because their stanza has no
    /// `capacities` (llama-swap reads an omitted usage as zero).
    pub uncharged: Vec<String>,
    pub excluded: Vec<String>,
    pub unconfirmed: Vec<String>,
}

/// `prune`: what was removed, or (with `status`) why there was nothing to do.
#[derive(Serialize)]
pub struct Prune {
    pub removed: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<&'static str>,
}

/// `prune` without `--yes`: what a real prune would remove.
#[derive(Serialize)]
pub struct PrunePreview {
    pub would_remove: Vec<String>,
}

/// `setup` when `llama-matrix.toml` already exists (not overwritten).
#[derive(Serialize)]
pub struct SetupExists {
    pub status: &'static str,
    pub path: String,
}

/// `setup` when a starter `llama-matrix.toml` was written.
#[derive(Serialize)]
pub struct SetupWritten {
    pub written: String,
    pub config: Option<String>,
    pub endpoint: String,
    pub budget: Option<f64>,
    pub gpu: Option<String>,
}

/// `configure get`/`set`: one key's effective value.
#[derive(Serialize)]
pub struct ConfigValue {
    pub key: String,
    pub value: String,
}

/// `configure unset`.
#[derive(Serialize)]
pub struct ConfigUnset {
    pub unset: String,
}

/// One row of `configure keys`.
#[derive(Serialize)]
pub struct SettingInfo {
    pub key: &'static str,
    pub desc: &'static str,
    pub default: &'static str,
}

/// A fatal error, rendered as `{ "error": ... }` on the `--json` failure path so a
/// machine consumer gets a structured document instead of a bare stderr line.
#[derive(Serialize)]
pub struct ErrorReport {
    pub error: String,
}
