//! Phase 2 - build the co-residency plan from measured footprints (pure).
//!
//! Policy = maximum flexibility, never OOM. Emit every maximal combination of
//! models that genuinely fits under `ceiling = budget - margin`, and never one
//! that doesn't (under-declaring is safe; over-declaring OOMs - Principle #1).
//!
//! Pipeline: collapse interchangeable variants into logical units → assign roles
//! (aux ride-alongs, image pool, llm knapsack subjects) → classify heavies →
//! knapsack the light units into maximal fitting packs → emit sets. Every emitted
//! set is checked against the fit invariant; a violation fails the build.

use std::collections::BTreeSet;

use anyhow::{bail, Result};

use crate::cache::Store;
use crate::config;
use crate::model::ModelType;
use crate::policy::{OnHostOverflow, OnOverflow, OnUnconfirmed, Policy};

/// Work budget for maximal-pack enumeration. Enumerating maximal fitting packs is
/// worst-case exponential in the light-unit count, so the recursion runs under a
/// node ceiling; past this many visited nodes we stop and fail over (never hang).
/// Sized so any physically plausible single-box roster completes with headroom
/// (a ~20-unit powerset is ~1M nodes) while a pathological roster stops in ~a
/// second. The "whole roster fits" common case is short-circuited before we ever
/// recurse, so this only bites the genuinely combinatorial regime.
const ENUM_NODE_BUDGET: usize = 5_000_000;

/// Ceiling on emitted maximal packs. A real matrix has tens; a roster of many
/// distinct pairwise-fitting units can yield C(n,k) maximal packs (thousands+),
/// which is an unusable block regardless. Past this many we stop and fail over.
const MAX_PACKS: usize = 1024;

/// A measured model handed to the builder.
#[derive(Debug, Clone)]
pub struct ModelFootprint {
    pub id: String,
    pub model_type: ModelType,
    /// Weight path as written in the command (used to collapse same-file variants).
    pub primary_file: Option<String>,
    /// GB delta over baseline - the footprint.
    pub d_total: f64,
    /// GB of host RAM this model costs while resident: what it was measured to add
    /// (`d_host`), plus the prompt-cache cap its command declares or the policy
    /// assumes. `None` where the store holds no host measurement, which disables the
    /// host check rather than guessing at it.
    pub host_gb: Option<f64>,
    /// GB of host prompt cache this model holds: the size its command declares, or
    /// the policy's assumption where it declares none. Zero for a backend that has no
    /// such cache.
    ///
    /// The **size**, not a flag for whether it was guessed, because this is the
    /// quantity a `-cram` suggestion has to solve for. Treating a declared `-cram` as
    /// unadjustable was a bug: an operator who set one and is still over the ceiling
    /// is exactly the person who needs to be told what value would fit.
    pub cache_gb: f64,
    /// Does this model hold a host prompt cache at all (a llama.cpp server), whether
    /// or not its size is declared? This is what `max_cache_holders_per_set` counts,
    /// because it is what spends the host budget.
    pub holds_cache: bool,
    /// The flag that sizes that cache on this backend: `-cram` for llama.cpp,
    /// `--cache-ram-bytes` for Gufo. Named by a host-RAM suggestion.
    pub cache_flag: &'static str,
    /// Does this model occupy a residency slot? A proxy entry fronts a service
    /// llama-swap does not allocate for, so it is reserved overhead like `margin`
    /// rather than something the cap should spend a slot on.
    pub occupies_slot: bool,
}

/// A logical model: one or more interchangeable variants, sized by the largest.
#[derive(Debug, Clone)]
struct Unit {
    /// Display key (DSL-safe), e.g. the base id or a group name.
    key: String,
    /// Member ids (quant/`-nothink` variants) - a `|` alternative group in the DSL.
    ids: Vec<String>,
    /// Footprint = the largest member's `d_total` (so any quant mix fits).
    size: f64,
    /// Host cost = the largest member's, for the same reason.
    host_size: Option<f64>,
    /// Prompt cache one loaded member holds, in GB. The largest across an
    /// alternation, since the set has to be safe for whichever loads.
    cache_gb: f64,
    /// Residency slots one loaded member costs: 1, or 0 for a proxy-only unit.
    slots: usize,
    /// Cache-holder slots one loaded member costs. Conservative across an
    /// alternation: if any member is a llama.cpp server, the unit can be one.
    cache_slots: usize,
}

impl Unit {
    /// The DSL reference for this unit: a single id, or a `(a | b)` alternative.
    fn expr(&self) -> String {
        if self.ids.len() == 1 {
            self.ids[0].clone()
        } else {
            format!("({})", self.ids.join(" | "))
        }
    }
    /// How many combinations this unit contributes to a set (its `|`-group size).
    fn fanout(&self) -> usize {
        self.ids.len().max(1)
    }
}

/// One emitted `sets:` entry, with the bookkeeping to prove it's safe.
#[derive(Debug, Clone)]
pub struct EmittedSet {
    pub name: String,
    pub expr: String,
    pub comment: String,
    /// baseline + Σ members (at max quant) + aux_cost - must be ≤ ceiling.
    pub footprint: f64,
    /// The same sum in host RAM: `host_baseline + Σ members + aux`. `None` when the
    /// host dimension is not being checked (see `MatrixPlan::host_ceiling`).
    pub host_footprint: Option<f64>,
    /// GB of prompt cache this set holds in total, and how many holders that is
    /// across. Together they are the lever: `-cram` sets the per-holder size, so a
    /// suggestion solves `(ceiling - (host_footprint - host_cache_gb)) / holders`.
    pub host_cache_gb: f64,
    pub host_cache_holders: usize,
    /// How many concrete combinations the set expands to: the product of its
    /// `|`-group sizes. Informational; llama-swap solves expressions symbolically
    /// and sets no limit on it.
    pub fanout: usize,
}

/// The two cardinality budgets a declared set spends, and what is left of them.
///
/// Separate from the GB ceiling because a count is not a quantity: no budget in
/// gigabytes can say "at most five models", and no model count can say "under
/// 107.5 GB". `usize::MAX` means uncapped, so an unset knob costs nothing and
/// behaves exactly as before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slots {
    /// Models resident at once. Proxies do not count: they front a service
    /// llama-swap does not allocate for (see [`ModelFootprint::occupies_slot`]).
    models: usize,
    /// Of those, llama.cpp servers holding a host prompt cache. This is the count
    /// that tracks what the host budget actually spends.
    caches: usize,
}

impl Slots {
    fn none() -> Slots {
        Slots { models: 0, caches: 0 }
    }

    /// The cap from policy; an unset knob is `usize::MAX`, not zero.
    fn cap(policy: &Policy) -> Slots {
        Slots {
            models: policy.max_models_per_set.unwrap_or(usize::MAX),
            caches: policy.max_cache_holders_per_set.unwrap_or(usize::MAX),
        }
    }

    fn is_capped(self) -> bool {
        self.models != usize::MAX || self.caches != usize::MAX
    }

    fn plus(self, unit: &Unit) -> Slots {
        Slots {
            models: self.models.saturating_add(unit.slots),
            caches: self.caches.saturating_add(unit.cache_slots),
        }
    }

    /// What is left of `self` after `spent`, floored at zero.
    fn minus(self, spent: Slots) -> Slots {
        Slots {
            models: self.models.saturating_sub(spent.models),
            caches: self.caches.saturating_sub(spent.caches),
        }
    }

    /// Does a budget of `self` admit a set costing `wanted`?
    fn admits(self, wanted: Slots) -> bool {
        wanted.models <= self.models && wanted.caches <= self.caches
    }
}

/// One set that costs more host RAM than the ceiling, broken down.
///
/// The bare `(name, GB)` it replaced said *which* sets were over and never *why*,
/// leaving the operator to split each expression and join every member back to its
/// `d_host` by hand. Every term here is already computed to decide the set was over.
#[derive(Debug, Clone, serde::Serialize)]
pub struct HostOver {
    pub set: String,
    /// Total host RAM the set costs.
    pub needed: f64,
    /// The box's floor, present in every set.
    pub baseline: f64,
    /// Sum of the members' measured `d_host`.
    pub measured: f64,
    /// Sum of the members' prompt caches, declared or assumed.
    pub caches: f64,
    /// How many members hold one: what a `-cram` would divide.
    pub holders: usize,
    /// The heaviest members by host cost, largest first.
    pub top: Vec<(String, f64)>,
}

/// What the over-ceiling sets have in common, which is the actionable part when
/// there are two hundred of them.
///
/// A list of eight arbitrary names followed by "and 200 more" is the least useful
/// truncation available: the names are interchangeable, the *pattern* is the
/// information. Every over set holding the same number of cache holders says the
/// cap is the lever; the same two models appearing in all of them says those two
/// are.
#[derive(Debug, Clone, serde::Serialize)]
pub struct HostOverShape {
    pub sets: usize,
    /// Cache-holder count, when every over set has the same one.
    pub common_holders: Option<usize>,
    /// Models present in *every* over set.
    pub always_present: Vec<String>,
    /// Smallest and largest host cost among them, so the spread is visible.
    pub needed_min: f64,
    pub needed_max: f64,
}

/// The per-set cardinality caps in force, and the largest set actually emitted, so a
/// reader can tell whether a cap is binding or merely set.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct SetCaps {
    pub max_models: Option<usize>,
    pub max_cache_holders: Option<usize>,
    pub largest_models: usize,
    pub largest_cache_holders: usize,
}

/// Smallest saving worth telling an operator about. Below this it is measurement
/// noise or a rounding difference, and a list of those trains people to skip the list.
const MIN_CHEAPER_SAVING_GB: f64 = 1.0;

/// A footprint this box has already measured for a model, smaller than the one its
/// current flags produce.
///
/// Not advice. A smaller footprint is almost always a smaller context or batch, which
/// is a trade the operator makes, not one the tool makes for them. What the tool can
/// say is that the trade has a *measured* price on this box rather than a guessed one.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Cheaper {
    pub id: String,
    /// GB at the flags the config declares now.
    pub current: f64,
    /// GB at the cheaper measured flags.
    pub alternative: f64,
    /// Memory tokens the cheaper measurement has that the current one does not.
    pub instead: String,
    /// Memory tokens the current one has that the cheaper one does not.
    pub rather_than: String,
    pub measured_at: String,
}

impl Cheaper {
    pub fn saving(&self) -> f64 {
        self.current - self.alternative
    }
}

/// The full generated plan, ready to render (see `matrix`).
#[derive(Debug, Clone)]
pub struct MatrixPlan {
    pub vars: Vec<(String, String)>,
    pub evict_costs: Vec<(String, u32)>,
    pub sets: Vec<EmittedSet>,
    pub warnings: Vec<String>,
    pub excluded: Vec<String>,
    /// Has `validate` never run on this box? The plan sums solo footprints and
    /// nothing has checked that sum against the device (SPEC §7.5). Not a warning:
    /// it is the normal starting state, and the plan is unchecked rather than wrong.
    pub unvalidated: bool,
    /// Models this box has already measured at a smaller footprint under other flags.
    /// Reported, never acted on: the trade is the operator's (see [`Cheaper`]).
    pub cheaper: Vec<Cheaper>,
    /// Models whose footprint the operator hand-set rather than the tool measuring
    /// (a fronted service with a placeholder `cmd`). Stated so a reader knows which
    /// numbers in the plan are declarations, not evidence.
    pub hand_set: Vec<String>,
    /// Models whose footprint was recorded without confirming the allocation
    /// finished, so it may be under-measured (SPEC §7.2). Named here whatever
    /// `on_unconfirmed` did with them, so a `--json` consumer can see them even under
    /// the default `warn`, where they are still packed.
    pub unconfirmed: Vec<String>,
    pub baseline: f64,
    pub budget: f64,
    pub margin: f64,
    pub ceiling: f64,
    pub aux_cost: f64,
    pub n_packs: usize,
    pub n_heavies: usize,
    /// The host-RAM ceiling each set was checked against, when it was checked at
    /// all. `None` means the check did not run, and `host_skipped` says why.
    pub host_ceiling: Option<f64>,
    /// Why the host check did not run, when it did not.
    pub host_skipped: Option<String>,
    /// The cardinality caps in force and how close the emitted block came to them;
    /// `None` when neither cap is set.
    pub caps: Option<SetCaps>,
    /// Sets whose host cost exceeds `host_ceiling`, broken down.
    pub host_over: Vec<HostOver>,
    /// What those sets have in common; `None` when none are over.
    pub host_over_shape: Option<HostOverShape>,
    /// The largest uniform `-cram` (in GB) that would bring every over-budget set
    /// under the host ceiling, when one exists. `None` means either nothing is over,
    /// or no `-cram` can fix it because the overrun is not in the caches.
    pub host_cram_gb: Option<f64>,
}

/// Inputs to a build. `budget` is already resolved (policy override, else the
/// detected total); `baseline` is the empty-pool occupancy.
pub struct BuildInput<'a> {
    pub models: &'a [ModelFootprint],
    pub policy: &'a Policy,
    pub baseline: f64,
    pub budget: f64,
    /// The host-RAM budget to check each set against. `None` skips the host check
    /// entirely, which is what a box that cannot report host RAM gets.
    pub host: Option<HostBudget>,
}

/// The host-RAM side of the fit: what the box has, and what it holds with nothing
/// loaded. Both measured (SPEC §7.4); `Policy::host_budget` may override the total.
#[derive(Debug, Clone, Copy)]
pub struct HostBudget {
    /// Host RAM held with no model loaded: the OS and everything else the box runs.
    pub baseline: f64,
    /// Host RAM to plan against.
    pub total: f64,
}

/// What the config and the measurement store say about each model, resolved once for
/// every router's output: the footprints to plan with, the budget, and the evidence
/// notes a plan reports alongside them.
pub struct Resolved {
    pub footprints: Vec<ModelFootprint>,
    pub budget: f64,
    pub baseline: f64,
    /// Dedicated VRAM, when the GPU pool also spans GTT (see `cache::BoxMeta`).
    pub vram_total: Option<f64>,
    /// The host budget, or why the host side cannot be planned.
    pub host: std::result::Result<HostBudget, String>,
    /// Models with no usable measurement.
    pub unmeasured: Vec<String>,
    /// Footprints recorded without a confirmed allocation, kept per `on_unconfirmed`.
    pub unconfirmed: Vec<String>,
    /// Unconfirmed footprints `on_unconfirmed = "exclude"` left out.
    pub dropped_unconfirmed: Vec<String>,
    /// Warnings about footprints that look under-measured for their weights.
    pub suspect: Vec<String>,
    /// Footprints measured while something else was resident.
    pub contended: Vec<String>,
    pub cheaper: Vec<Cheaper>,
    pub hand_set: Vec<String>,
    /// Store-level warnings (a newer writer, an additivity check over the margin).
    pub store_warnings: Vec<String>,
    /// Has `validate` never run on this box?
    pub unvalidated: bool,
}

/// Load the llama-swap config + measurement store and resolve every model's
/// footprint. `budget_override` is the `--budget` flag, if any; budget resolution
/// never guesses: override, else the configured budget, else the detected pool.
pub fn resolve_footprints(
    config_path: &str,
    policy: &Policy,
    budget_override: Option<f64>,
    store: &Store,
) -> Result<Resolved> {
    let parsed = config::parse_file(config_path, policy)?;
    let box_meta = store.read_box()?;
    let budget = budget_override
        .or(policy.budget)
        .or(box_meta.detected_total)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no budget set - pass --budget <GB>, set `budget` in llama-matrix.toml, or run \
                 `measure` to detect the pool"
            )
        })?;

    let mut footprints = Vec::new();
    let mut unmeasured = Vec::new();
    // A footprint whose allocation was never confirmed may be a mid-load plateau
    // rather than the real number, which is the one error direction that OOMs
    // (Principle 1). `on_unconfirmed` decides what to do about it; either way the ids
    // are named in the plan so no consumer has to guess which numbers are evidence.
    let mut unconfirmed: Vec<String> = Vec::new();
    let mut dropped_unconfirmed: Vec<String> = Vec::new();
    let mut suspect: Vec<String> = Vec::new();
    // Footprints measured while something else was in the pool (SPEC §7.3). Named
    // because they explain a thinner matrix than the box can actually hold: they can
    // only be too high, so they cost packs rather than risking a pack that does not
    // fit, and re-measuring on a quiet box is what recovers them.
    let mut contended: Vec<String> = Vec::new();
    let mut cheaper: Vec<Cheaper> = Vec::new();
    // Models with no recorded host footprint. One of these disables the host check
    // for the whole plan: a partial host sum is not a smaller answer, it is a wrong
    // one, and reporting it as a budget would be worse than reporting nothing.
    let mut host_unmeasured: Vec<String> = Vec::new();
    // Footprints the operator wrote down rather than the tool measuring. Reported
    // once, plainly, because they are the one place a number enters the matrix
    // without evidence behind it (Principle 7), and never as a warning, because
    // there is nothing to fix.
    let mut hand_set_ids: Vec<String> = Vec::new();
    for record in &parsed.models {
        let Some(measurement) = store.select(&record.id, &record.param_hash)? else {
            unmeasured.push(record.id.clone());
            continue;
        };
        // A hand-set proxy entry is not a measurement and the confirmation question
        // does not apply to it: `allocation_confirmed` asks whether the load-trigger
        // finished, and this model never loads (a fronted service with a placeholder
        // `cmd`, SPEC §2, §6). Treating it as unconfirmed put a warning on the build
        // that could never be cleared by any amount of measuring, and because such a
        // model is usually aux it rode along in every set: on one live roster it
        // named 224 of 229 sets, every time, forever. A warning nobody can act on is
        // a warning everybody learns to skip.
        let hand_set = record.model_type == ModelType::TtsProxy;
        if hand_set {
            hand_set_ids.push(record.id.clone());
        }
        if !hand_set && !measurement.is_confirmed() {
            unconfirmed.push(record.id.clone());
            match policy.on_unconfirmed {
                OnUnconfirmed::Error => bail!(
                    "`{}`'s footprint was recorded without confirming that the model finished \
                     allocating, so it may be under-measured and a matrix built from it may not \
                     fit; re-run `llama-matrix measure`, or set `on_unconfirmed` to \"warn\" or \
                     \"exclude\"",
                    record.id
                ),
                OnUnconfirmed::Exclude => {
                    dropped_unconfirmed.push(record.id.clone());
                    continue;
                }
                OnUnconfirmed::Warn => {}
            }
        }
        if let (true, true, Some(ratio), Some(weights)) = (
            crate::model::weight_floor_applies(&record.cmd),
            measurement.below_weight_floor(),
            measurement.weight_ratio(),
            measurement.weights_gb,
        ) {
            suspect.push(format!(
                "`{}` measured {:.2} GB, only {:.0}% of the {weights:.2} GB of weights its \
                 command loads - a fully offloaded model cannot hold much less than its weights, \
                 so this footprint may be under-measured (partial offload with -ngl/-ot/--cpu-moe \
                 is a legitimate reason to sit lower)",
                record.id,
                measurement.d_total,
                ratio * 100.0
            ));
        }
        if measurement.contended == Some(true) {
            contended.push(record.id.clone());
        }
        // This box may already have measured what this model costs configured
        // differently. That is worth surfacing near a ceiling, and it is on disk.
        if let Some(other) =
            store.cheaper_than(&record.id, &record.param_hash, MIN_CHEAPER_SAVING_GB)?
        {
            cheaper.push(Cheaper {
                id: record.id.clone(),
                current: measurement.d_total,
                alternative: other.d_total,
                instead: crate::param_hash::token_difference(&other.params, &measurement.params),
                rather_than: crate::param_hash::token_difference(
                    &measurement.params,
                    &other.params,
                ),
                measured_at: other.measured_at.clone(),
            });
        }
        // Host cost = what the load was measured to add, plus the prompt cache the
        // process will fill on its own. The cap is read from the LIVE command, not
        // from the measurement: `-cram` moves host RAM only, so a footprint taken at
        // one value describes the GPU at any other, and changing it must not cost a
        // re-measure. A backend that is not llama.cpp has no such cache.
        // A proxy entry fronts a service llama-swap does not start, so it holds no
        // host RAM of llama-swap's: whatever the fronted service uses is already in
        // `host_baseline`, which is read with nothing loaded. Zero, not unknown - and
        // the difference is load-bearing, because "unknown" for one never-measurable
        // model would disable the host check for the whole plan, permanently.
        if record.model_type == ModelType::TtsProxy {
            // Typed a proxy (usually by `[types]`) while its command starts a real
            // server: it is charged no host RAM and no slot, yet runs a process.
            if !crate::model::looks_like_proxy(&record.cmd) {
                suspect.push(format!(
                    "`{}` is typed `tts-proxy`, which is charged no host RAM and no model slot, \
                     but its command starts a real server. If llama-swap runs it, drop it from \
                     `[types]` so it is planned by what it runs",
                    record.id
                ));
            }
            footprints.push(ModelFootprint {
                id: record.id.clone(),
                model_type: record.model_type,
                primary_file: record.primary_file.clone(),
                d_total: measurement.d_total,
                host_gb: Some(0.0),
                cache_gb: 0.0,
                holds_cache: false,
                cache_flag: "-cram",
                // Reserved overhead, not a scheduled unit: see the field's docs.
                occupies_slot: false,
            });
            continue;
        }
        // A llama.cpp server holds a host prompt cache whether or not the command
        // says so. Whether the *size* is declared decides both the number used and
        // whether a `-cram` suggestion could help this entry.
        let cache = crate::model::host_cache(&record.cmd, record.model_type);
        let holds_cache = cache.holds;
        let cache_gb = if holds_cache {
            cache.declared_gb.unwrap_or(policy.host_cache_gb)
        } else {
            0.0
        };
        let host_gb = measurement.d_host.map(|measured| measured + cache_gb);
        if host_gb.is_none() {
            host_unmeasured.push(record.id.clone());
        }
        footprints.push(ModelFootprint {
            id: record.id.clone(),
            model_type: record.model_type,
            primary_file: record.primary_file.clone(),
            d_total: measurement.d_total,
            host_gb,
            cache_gb,
            holds_cache,
            cache_flag: cache.flag,
            occupies_slot: true,
        });
    }

    let host = (box_meta.host_baseline, policy.host_budget.or(box_meta.host_total));
    let host_budget = match host {
        _ if !host_unmeasured.is_empty() => Err(format!(
            "{} model(s) have no recorded host-RAM footprint, so a pack's host cost cannot be \
             totalled: {}. Re-run `llama-matrix measure --force` to record it",
            host_unmeasured.len(),
            name_list(&host_unmeasured)
        )),
        (Some(baseline), Some(total)) => Ok(HostBudget { baseline, total }),
        _ => Err(
            "this box records no host-RAM total or baseline, so packs are checked against the \
             GPU only. Re-run `llama-matrix measure` on a platform that can report host RAM, or \
             set `host_budget`"
                .to_string(),
        ),
    };

    let mut store_warnings = Vec::new();
    // Before anything derived from the store: if a newer build wrote it, this one has
    // been silently dropping fields it does not recognise, and every number below is
    // a partial reading of it.
    if let Some(newer) = store.written_by_newer()? {
        store_warnings.push(format!(
            "this measurement store was written by llama-matrix {newer}, newer than the {} \
             running here. Fields that version records and this one does not know are being \
             ignored, silently, so this plan is built from a partial reading of the store. \
             Upgrade before trusting it",
            crate::cache::WRITER_VERSION
        ));
    }
    // What `validate` last found, if it has run. The plan is a sum of solo
    // footprints; this is the only recorded evidence about whether that sum holds on
    // this box.
    let mut unvalidated = false;
    match &box_meta.additivity_check {
        Some(check) if check.error > policy.margin => store_warnings.push(format!(
            "`validate` measured `{}` at {:.2} GB against a predicted {:.2} GB, so footprints are \
             {:+.2} GB from additive on this box and the {:.1} GB margin does not absorb it: a \
             planned combination may not fit. Raise `margin` to at least {:.1} and rebuild",
            check.combo.join(" + "),
            check.measured,
            check.predicted,
            check.error,
            policy.margin,
            (check.error * 2.0).max(policy.margin)
        )),
        Some(_) => {}
        // Not a warning: a box that has never run `validate` is the normal starting
        // state, and the plan is not wrong, only unchecked against the device.
        None => unvalidated = true,
    }
    // Biggest saving first: a list an operator reads top-down should start with the
    // one that would change their plan most.
    cheaper.sort_by(|left, right| {
        right.saving().partial_cmp(&left.saving()).unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(Resolved {
        footprints,
        budget,
        baseline: box_meta.baseline,
        vram_total: box_meta.vram_total,
        host: host_budget,
        unmeasured,
        unconfirmed,
        dropped_unconfirmed,
        suspect,
        contended,
        cheaper,
        hand_set: hand_set_ids,
        store_warnings,
        unvalidated,
    })
}

/// Load the config and store and compute the matrix plan. Shared by the `build`,
/// `drift` and `validate` verbs (so a second frontend never reimplements it).
pub fn resolve_plan(
    config_path: &str,
    policy: &Policy,
    budget_override: Option<f64>,
    store: &Store,
) -> Result<MatrixPlan> {
    let resolved = resolve_footprints(config_path, policy, budget_override, store)?;
    plan_matrix(resolved, policy)
}

/// The matrix plan for already-resolved footprints.
pub fn plan_matrix(resolved: Resolved, policy: &Policy) -> Result<MatrixPlan> {
    let Resolved {
        footprints,
        budget,
        baseline,
        vram_total: _,
        host: host_budget,
        unmeasured,
        unconfirmed,
        dropped_unconfirmed,
        suspect,
        contended,
        cheaper,
        hand_set,
        store_warnings,
        unvalidated,
    } = resolved;
    let mut plan = build(&BuildInput {
        models: &footprints,
        policy,
        baseline,
        budget,
        host: host_budget.as_ref().ok().copied(),
    })?;
    if let Err(reason) = host_budget {
        plan.host_skipped = Some(reason);
    }
    plan.warnings.extend(store_warnings);
    plan.excluded.extend(unmeasured);
    plan.warnings.extend(suspect);
    plan.hand_set = hand_set;
    plan.cheaper = cheaper;
    plan.unvalidated = unvalidated;
    if !contended.is_empty() {
        plan.warnings.push(format!(
            "{} footprint(s) were measured while something else was resident, so they are \
             probably too high and this matrix is probably smaller than the box can hold: {}. \
             Quiesce anything that requests models - health probes and pollers especially - and \
             re-measure with `llama-matrix measure --force`",
            contended.len(),
            name_list(&contended)
        ));
    }
    if !dropped_unconfirmed.is_empty() {
        plan.warnings.push(format!(
            "{} footprint(s) were recorded without confirming that the model finished allocating, \
             and are excluded from the matrix (a safe under-declaration): {} - re-run \
             `llama-matrix measure` to confirm them",
            dropped_unconfirmed.len(),
            name_list(&dropped_unconfirmed)
        ));
        plan.excluded.extend(dropped_unconfirmed);
    } else if !unconfirmed.is_empty() {
        // Naming the *sets* is the point: the models alone read as a housekeeping
        // note, while "these declared combinations may not fit" is the actual risk,
        // and one unconfirmed aux model puts every set on that list.
        let dependents = sets_naming(&plan.sets, &unconfirmed);
        plan.warnings.push(format!(
            "{} footprint(s) recorded without confirming the model finished allocating, so \
             possibly under-measured: {}. Declared sets that depend on them, which may therefore \
             not fit: {}. Re-run `llama-matrix measure` to confirm them, or set `on_unconfirmed` \
             to \"exclude\" to leave them out of the matrix",
            unconfirmed.len(),
            name_list(&unconfirmed),
            // Past a handful, the ratio is the actionable fact and the names are
            // not: one unconfirmed aux model rides along in nearly every set, and
            // "223 of 224" says that where eight pack names followed by a count
            // does not.
            if dependents.len() > NAMES_SHOWN {
                format!("{} of the {} declared sets", dependents.len(), plan.sets.len())
            } else {
                name_list(&dependents)
            }
        ));
    }
    plan.unconfirmed = unconfirmed;
    Ok(plan)
}

/// The model ids and `+helper` references a set expression names.
fn expr_tokens(expr: &str) -> impl Iterator<Item = &str> {
    expr.split(|character: char| {
        character.is_whitespace() || matches!(character, '&' | '|' | '(' | ')')
    })
    .filter(|token| !token.is_empty())
}

/// Names of the emitted sets that depend on any of `ids`, directly or through a
/// helper set (`+g_*`, `+aux`) that names one.
///
/// The indirection is the interesting half: a variant-collapsed model appears in a
/// pack only as `+g_<key>`, and an aux model appears only as `+aux` - so a single
/// under-measured aux model taints *every* set, which a direct-only search would
/// report as tainting none.
fn sets_naming(sets: &[EmittedSet], ids: &[String]) -> Vec<String> {
    let names_an_id =
        |expr: &str| expr_tokens(expr).any(|token| ids.iter().any(|id| id == token));
    let helper_refs: Vec<String> = sets
        .iter()
        .filter(|set| names_an_id(&set.expr))
        .map(|set| format!("+{}", set.name))
        .collect();
    sets.iter()
        .filter(|set| {
            names_an_id(&set.expr)
                || expr_tokens(&set.expr)
                    .any(|token| helper_refs.iter().any(|reference| reference == token))
        })
        .map(|set| set.name.clone())
        .collect()
}

/// Every model id a set actually puts in memory, expanding its `+helper` references
/// one level (`+aux`, `+g_<key>`).
///
/// A `|` alternative group contributes only its **first** member: llama-swap loads
/// one of them, and the plan already sized the unit by the largest, so naming them
/// all would ask for a combination that can never exist.
pub fn set_member_ids(sets: &[EmittedSet], set: &EmittedSet) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    for term in terms(&set.expr) {
        match term.strip_prefix('+') {
            Some(helper) => {
                if let Some(referenced) = sets.iter().find(|other| other.name == helper) {
                    for inner in terms(&referenced.expr) {
                        push_unique(&mut ids, inner.trim_start_matches('+'));
                    }
                }
            }
            None => push_unique(&mut ids, term),
        }
    }
    ids
}

/// An expression's `&`-separated terms, each reduced to one id: the term itself, or
/// the first alternative of a `(a | b)` group.
fn terms(expr: &str) -> Vec<&str> {
    expr.split('&').filter_map(|term| expr_tokens(term).next()).collect()
}

/// A set's `&` terms with its `+helper` references expanded, each term the set of
/// ids it may be: one id, or the members of a `(a | b)` alternation.
fn set_terms(sets: &[EmittedSet], set: &EmittedSet) -> Vec<BTreeSet<String>> {
    let mut out = Vec::new();
    for term in set.expr.split('&') {
        let term = term.trim();
        if let Some(helper) = term.strip_prefix('+') {
            if let Some(referenced) = sets.iter().find(|other| other.name == helper) {
                out.extend(set_terms(sets, referenced));
            }
            continue;
        }
        let ids: BTreeSet<String> = expr_tokens(term).map(str::to_string).collect();
        if !ids.is_empty() {
            out.push(ids);
        }
    }
    out
}

/// Does a set of `big` terms allow every combination a set of `small` terms does?
/// True when each small term maps to a distinct big term offering at least its ids.
fn covers(big: &[BTreeSet<String>], small: &[BTreeSet<String>]) -> bool {
    fn assign(index: usize, small: &[BTreeSet<String>], big: &[BTreeSet<String>], used: &mut [bool]) -> bool {
        if index == small.len() {
            return true;
        }
        for (slot, term) in big.iter().enumerate() {
            if !used[slot] && small[index].is_subset(term) {
                used[slot] = true;
                if assign(index + 1, small, big, used) {
                    return true;
                }
                used[slot] = false;
            }
        }
        false
    }
    small.len() <= big.len() && assign(0, small, big, &mut vec![false; big.len()])
}

fn push_unique(ids: &mut Vec<String>, id: &str) {
    if !id.is_empty() && !ids.iter().any(|seen| seen == id) {
        ids.push(id.to_string());
    }
}

/// Two decimals, so a reported figure reads as a measurement rather than as float
/// noise. (`measure` has its own; this is the pure half of the crate.)
fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

/// A cap for a message: the number, or "unset" for `usize::MAX`.
fn render_cap(cap: usize) -> String {
    if cap == usize::MAX {
        "unset".to_string()
    } else {
        cap.to_string()
    }
}

/// A `-cram` value as the flag takes it: whole MiB, rounded DOWN to a multiple of
/// 256 so the suggestion is a round number that is never larger than what fits.
fn cram_mib(gb: f64) -> u64 {
    let mib = (gb * 1024.0) as u64;
    (mib / 256) * 256
}

/// How many names a warning spells out before it starts counting instead.
///
/// A 25-model roster produces a couple of hundred packs, and one unconfirmed aux
/// model taints every one of them. Naming them all is not information: it is
/// unreadable in a terminal, and `matrix::render` copies the warning into
/// `config.yaml` as a single multi-kilobyte comment line. Eight is enough to
/// recognise the shape of the list and act on it.
const NAMES_SHOWN: usize = 8;

/// Render names for a human-readable warning, bounded by [`NAMES_SHOWN`].
fn name_list<S: AsRef<str>>(names: &[S]) -> String {
    fn render<S: AsRef<str>>(slice: &[S]) -> String {
        slice.iter().map(AsRef::as_ref).collect::<Vec<_>>().join(", ")
    }
    match names.len() {
        0 => "none".to_string(),
        count if count <= NAMES_SHOWN => render(names),
        count => format!("{}, and {} more", render(&names[..NAMES_SHOWN]), count - NAMES_SHOWN),
    }
}

/// Sanitize an id into a DSL-safe set-name fragment.
fn safe_key(source: &str) -> String {
    source
        .chars()
        .map(|character| if character.is_ascii_alphanumeric() { character } else { '_' })
        .collect()
}

/// Collapse llm models into logical units. Flat: group by shared weight file
/// (same file ⇒ same model, e.g. `-nothink` twins), else the id is its own unit.
/// Family: additionally merge any units whose ids appear in a declared `[groups]`.
fn collapse_units(llm_models: &[&ModelFootprint], policy: &Policy) -> Vec<Unit> {
    // Flat base: bucket by primary_file (fallback: the id itself), file order kept.
    let mut file_order: Vec<String> = Vec::new();
    let mut by_file: std::collections::HashMap<String, Vec<&ModelFootprint>> =
        std::collections::HashMap::new();
    for model in llm_models {
        let file_key = model.primary_file.clone().unwrap_or_else(|| model.id.clone());
        by_file.entry(file_key.clone()).or_default().push(model);
        if !file_order.contains(&file_key) {
            file_order.push(file_key);
        }
    }
    let mut units: Vec<Unit> = file_order
        .iter()
        .map(|file_key| {
            let members = &by_file[file_key];
            let ids: Vec<String> = members.iter().map(|model| model.id.clone()).collect();
            let size = members.iter().map(|model| model.d_total).fold(0.0_f64, f64::max);
            // The largest member decides the host cost too: a set naming a `|` group
            // has to hold whichever member is loaded.
            let host_size = members
                .iter()
                .map(|model| model.host_gb)
                .try_fold(0.0_f64, |largest, host| Some(largest.max(host?)));
            Unit {
                key: safe_key(&ids[0]),
                ids,
                size,
                host_size,
                cache_gb: members.iter().map(|model| model.cache_gb).fold(0.0_f64, f64::max),
                slots: usize::from(members.iter().any(|model| model.occupies_slot)),
                cache_slots: usize::from(members.iter().any(|model| model.holds_cache)),
            }
        })
        .collect();

    // A declared group applies whenever it is declared. It used to be gated behind
    // `strategy = "family"`, which made a hand-written `[groups]` silently inert on
    // the default strategy: no warning, no error, an emitted block identical to the
    // one before it, which reads as "I misunderstood the syntax" rather than "the
    // feature is off". That is the same failure `[roles]` had, and the same fix.
    if !policy.groups.is_empty() {
        units = apply_groups(units, policy);
    }
    units
}

/// Merge units whose member ids fall in a declared group into one unit per group.
fn apply_groups(units: Vec<Unit>, policy: &Policy) -> Vec<Unit> {
    let mut grouped: Vec<Unit> = Vec::new();
    let mut consumed: BTreeSet<usize> = BTreeSet::new();
    for (group_name, group_ids) in &policy.groups {
        let group_set: BTreeSet<&str> = group_ids.iter().map(String::as_str).collect();
        let mut ids: Vec<String> = Vec::new();
        let mut size = 0.0_f64;
        let mut host_size = Some(0.0_f64);
        let mut cache_gb = 0.0_f64;
        let mut slots = 0;
        let mut cache_slots = 0;
        for (index, unit) in units.iter().enumerate() {
            if consumed.contains(&index) {
                continue;
            }
            if unit.ids.iter().any(|id| group_set.contains(id.as_str())) {
                consumed.insert(index);
                ids.extend(unit.ids.iter().cloned());
                size = size.max(unit.size);
                host_size = match (host_size, unit.host_size) {
                    (Some(largest), Some(host)) => Some(largest.max(host)),
                    _ => None,
                };
                cache_gb = cache_gb.max(unit.cache_gb);
                slots = slots.max(unit.slots);
                cache_slots = cache_slots.max(unit.cache_slots);
            }
        }
        if !ids.is_empty() {
            grouped.push(Unit {
                key: safe_key(group_name),
                ids,
                size,
                host_size,
                cache_gb,
                slots,
                cache_slots,
            });
        }
    }
    for (index, unit) in units.into_iter().enumerate() {
        if !consumed.contains(&index) {
            grouped.push(unit);
        }
    }
    grouped
}

/// Enumerate the **maximal** fitting packs of `sizes` directly: every subset whose
/// total ≤ `limit` that no further unit can be added to without exceeding it.
/// Emitting only maximal packs is sufficient - llama-swap treats any subset of a
/// declared set as valid (ARCHITECTURE §4.3) - and recording maximality inline (an
/// O(n) test per node) avoids the previous enumerate-all-subsets-then-filter pass,
/// whose maximal filter was O(subsets²) and hung on a large light-unit roster.
///
/// `node_budget` bounds the recursion and `results` is capped at `MAX_PACKS`:
/// enumerating maximal packs is worst-case exponential, so if either limit is hit
/// the walk stops and returns `false` (truncated). The packs collected so far are
/// still valid and safe - a smaller declaration never OOMs (Principle #1) - and the
/// caller warns and applies `on_overflow`. Returns `true` iff the walk completed.
#[allow(clippy::too_many_arguments)]
fn enumerate_maximal_packs(
    start: usize,
    chosen: &mut Vec<usize>,
    running_total: f64,
    running_slots: Slots,
    candidates: &[&Unit],
    limit: f64,
    room: Slots,
    node_budget: &mut usize,
    results: &mut Vec<Vec<usize>>,
) -> bool {
    if *node_budget == 0 || results.len() >= MAX_PACKS {
        return false;
    }
    *node_budget -= 1;

    let admits = |index: usize, total: f64, slots: Slots| {
        total + candidates[index].size <= limit && room.admits(slots.plus(candidates[index]))
    };

    // Maximal ⟺ no unit outside `chosen` still fits, in GB *or* in slots. A cap
    // therefore changes what maximal means rather than filtering the results: a
    // six-unit pack dropped afterwards would take the five-unit combinations it
    // licensed with it, since llama-swap treats any subset of a declared set as
    // valid. (A fitting superset would add exactly such a unit, so "nothing
    // addable" is precisely "no fitting superset".)
    let nothing_addable = (0..candidates.len())
        .filter(|index| !chosen.contains(index))
        .all(|index| !admits(index, running_total, running_slots));
    if nothing_addable && !chosen.is_empty() {
        results.push(chosen.clone());
    }

    for index in start..candidates.len() {
        if admits(index, running_total, running_slots) {
            chosen.push(index);
            let completed = enumerate_maximal_packs(
                index + 1,
                chosen,
                running_total + candidates[index].size,
                running_slots.plus(candidates[index]),
                candidates,
                limit,
                room,
                node_budget,
                results,
            );
            chosen.pop();
            if !completed {
                return false;
            }
        }
    }
    true
}

/// Ceiling on the image choices declared beside one LLM set. A real roster has a
/// handful; past this many the rest are dropped with a warning, which is a safe
/// under-declaration.
const MAX_IMAGE_CHOICES: usize = 64;

/// Work budget for one image-choice enumeration, for the same reason as
/// [`ENUM_NODE_BUDGET`].
const IMAGE_NODE_BUDGET: usize = 200_000;

/// One way an image unit can be resident: the whole unit, or, for an alternation,
/// only its members up to some size.
#[derive(Debug, Clone)]
struct ImageOption {
    unit: Unit,
    /// How a set names it: the unit's own reference (`+g_<key>` or a bare id) when
    /// whole, else the narrowed alternation inline.
    reference: String,
}

/// An image unit's options, smallest first. A single model has one. An alternation
/// has one per distinct member size: the members up to that size, the last being the
/// whole unit under its own `reference`.
fn image_unit_options(
    unit: &Unit,
    image_models: &[&ModelFootprint],
    reference: String,
) -> Vec<ImageOption> {
    let mut members: Vec<&ModelFootprint> = unit
        .ids
        .iter()
        .filter_map(|id| image_models.iter().copied().find(|model| &model.id == id))
        .collect();
    if unit.ids.len() == 1 || members.len() != unit.ids.len() {
        return vec![ImageOption { unit: unit.clone(), reference }];
    }
    members.sort_by(|left, right| {
        left.d_total.partial_cmp(&right.d_total).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut options = Vec::new();
    for count in 1..members.len() {
        if members[count].d_total <= members[count - 1].d_total {
            continue;
        }
        // Largest first, so the member a host check takes for the alternation (its
        // first) is the one that sized it.
        let prefix: Vec<&ModelFootprint> = members[..count].iter().rev().copied().collect();
        let narrowed = Unit {
            key: unit.key.clone(),
            ids: prefix.iter().map(|model| model.id.clone()).collect(),
            size: prefix[0].d_total,
            host_size: prefix
                .iter()
                .map(|model| model.host_gb)
                .try_fold(0.0_f64, |largest, host| Some(largest.max(host?))),
            cache_gb: prefix.iter().map(|model| model.cache_gb).fold(0.0_f64, f64::max),
            slots: usize::from(prefix.iter().any(|model| model.occupies_slot)),
            cache_slots: usize::from(prefix.iter().any(|model| model.holds_cache)),
        };
        let reference = narrowed.expr();
        options.push(ImageOption { unit: narrowed, reference });
    }
    options.push(ImageOption { unit: unit.clone(), reference });
    options
}

/// Every **maximal** choice of image options within `free` GB and `room` slots: at
/// most one option per image unit, such that no further unit can be added and no
/// chosen alternation widened to its next size. Ordered by image count, then total
/// size (quantised as packs are), then the references, so names stay stable across a
/// re-measure. When nothing fits, the one choice is the empty one.
///
/// The second value is `true` when the enumeration stopped at [`MAX_IMAGE_CHOICES`]
/// or its node budget; the choices returned are still valid.
fn maximal_image_choices(
    options: &[Vec<ImageOption>],
    free: f64,
    room: Slots,
) -> (Vec<Vec<&ImageOption>>, bool) {
    fn fits(chosen: &[Option<usize>], options: &[Vec<ImageOption>], free: f64, room: Slots) -> bool {
        let mut total = 0.0;
        let mut spent = Slots::none();
        for (unit, choice) in chosen.iter().enumerate() {
            if let Some(option) = choice {
                let option = &options[unit][*option];
                total += option.unit.size;
                spent = spent.plus(&option.unit);
            }
        }
        total <= free && room.admits(spent)
    }

    fn walk(
        unit: usize,
        chosen: &mut Vec<Option<usize>>,
        options: &[Vec<ImageOption>],
        free: f64,
        room: Slots,
        budget: &mut usize,
        results: &mut Vec<Vec<Option<usize>>>,
    ) -> bool {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        if unit == options.len() {
            let maximal = (0..options.len()).all(|other| {
                let mut grown = chosen.clone();
                grown[other] = match chosen[other] {
                    None => Some(0),
                    Some(option) if option + 1 < options[other].len() => Some(option + 1),
                    Some(_) => return true,
                };
                !fits(&grown, options, free, room)
            });
            if maximal {
                results.push(chosen.clone());
            }
            return true;
        }
        for choice in std::iter::once(None).chain((0..options[unit].len()).map(Some)) {
            chosen.push(choice);
            let completed =
                !fits(chosen, options, free, room) || walk(unit + 1, chosen, options, free, room, budget, results);
            chosen.pop();
            if !completed {
                return false;
            }
        }
        true
    }

    let mut results = Vec::new();
    let mut budget = IMAGE_NODE_BUDGET;
    let completed = walk(0, &mut Vec::new(), options, free, room, &mut budget, &mut results);
    let mut choices: Vec<Vec<&ImageOption>> = results
        .iter()
        .map(|chosen| {
            chosen
                .iter()
                .enumerate()
                .filter_map(|(unit, choice)| choice.map(|option| &options[unit][option]))
                .collect()
        })
        .collect();
    let quantised = |choice: &Vec<&ImageOption>| (riding_size(choice) * 10.0).round() as i64;
    let references =
        |choice: &Vec<&ImageOption>| choice.iter().map(|option| option.reference.clone()).collect::<Vec<_>>();
    choices.sort_by(|left, right| {
        right
            .len()
            .cmp(&left.len())
            .then_with(|| quantised(right).cmp(&quantised(left)))
            .then_with(|| references(left).cmp(&references(right)))
    });
    let truncated = !completed || choices.len() > MAX_IMAGE_CHOICES;
    choices.truncate(MAX_IMAGE_CHOICES);
    if choices.is_empty() {
        choices.push(Vec::new());
    }
    (choices, truncated)
}

/// The name of a set's `choice`-th image variant: the base name for the first, then
/// `<base>_2`, `<base>_3`, ...
fn choice_name(base: &str, choice: usize) -> String {
    if choice == 0 {
        base.to_string()
    } else {
        format!("{base}_{}", choice + 1)
    }
}

fn riding_suffix(riding: &[&ImageOption]) -> String {
    riding.iter().map(|option| format!(" & {}", option.reference)).collect()
}

fn riding_size(riding: &[&ImageOption]) -> f64 {
    riding.iter().map(|option| option.unit.size).sum()
}

fn riding_host(riding: &[&ImageOption]) -> f64 {
    riding.iter().map(|option| option.unit.host_size.unwrap_or(0.0)).sum()
}

fn riding_cache_gb(riding: &[&ImageOption]) -> f64 {
    riding.iter().map(|option| option.unit.cache_gb).sum()
}

fn riding_cache_slots(riding: &[&ImageOption]) -> usize {
    riding.iter().map(|option| option.unit.cache_slots).sum()
}

fn riding_fanout(riding: &[&ImageOption]) -> usize {
    riding.iter().map(|option| option.unit.fanout()).product()
}

/// Does `model` ride along as aux? Type-derived unless `[roles] aux` is non-empty,
/// in which case the list is authoritative (ARCHITECTURE §4.2).
pub(crate) fn is_aux(model: &ModelFootprint, policy: &Policy) -> bool {
    if policy.roles.aux.is_empty() {
        matches!(
            model.model_type,
            ModelType::Embed | ModelType::Rerank | ModelType::Stt | ModelType::Tts | ModelType::TtsProxy
        )
    } else {
        policy.roles.aux.contains(&model.id)
    }
}

/// Build the plan. Returns an error only if the fit invariant is violated (a bug)
/// or an overflow can't be resolved under `on_overflow = error`.
pub fn build(input: &BuildInput) -> Result<MatrixPlan> {
    let BuildInput {
        models,
        policy,
        baseline,
        budget,
        host,
    } = *input;
    let ceiling = budget - policy.margin;
    // The host ceiling, when the box can report one. Same shape as the GPU ceiling
    // so the two arithmetics read alike: a floor the box holds anyway, plus what
    // each resident model costs, against a total less a margin.
    let host_ceiling = host.map(|host| host.total - policy.host_margin);
    let host_of = |model: &ModelFootprint| model.host_gb.unwrap_or(0.0);

    // ---- roles (type-derived; a NON-EMPTY `[roles]` list is AUTHORITATIVE) ----
    // An explicit list REPLACES the derivation for that role instead of adding to
    // it, which is the only way an operator can take a type-derived model OUT of a
    // pool. That is the case that matters: `aux` is reserved in every emitted set,
    // so a large-but-rarely-used embed/rerank model taxes every combination, and the
    // operator needs to be able to demote it to an ordinary evictable unit.
    //
    // This was `override || derived` until 2026-08-28 - purely additive, so it could
    // only ever ADD a model to a pool and silently ignored any attempt to narrow one.
    // The docs advertise `[roles]` as an override, and AUX_EVICT_COST even reasons
    // about "the few cases where a `[roles]` override leaves an aux model out of some
    // sets" - an outcome the additive form could never produce. Parsing was covered
    // by a test; the *effect* was not, which is how it shipped. See the tests below.
    //
    // Trade-off of authoritative-when-non-empty: a list written to PROMOTE one extra
    // model into a pool must now also name the models that would otherwise be
    // derived, or they leave it. That is the honest reading of a table documented as
    // an override, and it fails VISIBLY (the emitted set changes) rather than
    // silently, which is what the additive form did.
    let is_aux = |model: &ModelFootprint| is_aux(model, policy);
    let is_image = |model: &ModelFootprint| {
        if policy.roles.images.is_empty() {
            model.model_type == ModelType::Image
        } else {
            policy.roles.images.contains(&model.id)
        }
    };

    let aux_models: Vec<&ModelFootprint> = models.iter().filter(|model| is_aux(model)).collect();
    let image_models: Vec<&ModelFootprint> = models
        .iter()
        .filter(|model| !is_aux(model) && is_image(model))
        .collect();
    let llm_models: Vec<&ModelFootprint> = models
        .iter()
        .filter(|model| !is_aux(model) && !is_image(model))
        .collect();

    let aux_cost: f64 = aux_models.iter().map(|model| model.d_total).sum();
    let aux_host: f64 = aux_models.iter().map(|model| host_of(model)).sum();
    let aux_cache_gb: f64 = aux_models.iter().map(|model| model.cache_gb).sum();
    let aux_cache_holders = aux_models.iter().filter(|model| model.holds_cache).count();
    let slot_cap = Slots::cap(policy);
    let aux_slots = Slots {
        models: aux_models.iter().filter(|model| model.occupies_slot).count(),
        caches: aux_models.iter().filter(|model| model.holds_cache).count(),
    };
    let has_aux = !aux_models.is_empty();
    // The ` & +aux` suffix is only valid when an `aux` set is actually emitted;
    // with no aux models it must be omitted, or the block would reference an
    // undefined `+aux` - an invalid config (Principle #7).
    let aux_ref = if has_aux { " & +aux" } else { "" };

    // ---- logical units + heavy classification ----
    //
    // The image pool goes through the same collapse as the LLM roster, which is what
    // lets `[groups]` reach it: a declared group of image models becomes one
    // alternation, so "one diffusion server at a time" is expressible. Before this
    // the pool was a flat list of `ModelFootprint`s that `[groups]` never saw, and an
    // operator who wrote the group got no group and no diagnostic.
    let units = collapse_units(&llm_models, policy);
    let image_units = collapse_units(&image_models, policy);
    let smallest_other_unit = |index: usize| -> f64 {
        units
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != index)
            .map(|(_, unit)| unit.size)
            .fold(f64::INFINITY, f64::min)
    };
    let is_heavy = |index: usize, unit: &Unit| -> bool {
        let other = smallest_other_unit(index);
        let other = if other.is_finite() { other } else { 0.0 };
        baseline + unit.size + other + aux_cost > ceiling
    };
    let (heavy_indices, light_indices): (Vec<usize>, Vec<usize>) =
        (0..units.len()).partition(|&index| is_heavy(index, &units[index]));

    // ---- knapsack over light units → maximal fitting packs ----
    // Enumerate maximal fitting packs directly (each comes out maximal, so no
    // O(subsets²) superset-filter pass). Two shapes are handled cheaply:
    //   • whole light roster fits at once → the single maximal pack is all of it
    //     (short-circuits the powerset for the common "everything co-resides" case);
    //   • otherwise a bounded recursive walk, which fails over (below) if a roster
    //     of many pairwise-fitting distinct units would produce too many packs.
    let light_units: Vec<&Unit> = light_indices.iter().map(|&index| &units[index]).collect();
    let members_limit = ceiling - baseline - aux_cost;
    // Aux rides along in nearly every set, so its slots come off the top before the
    // knapsack sees a budget. On a roster whose aux is a whisper server and a proxy,
    // that is one model slot and no cache slot.
    let members_room = slot_cap.minus(aux_slots);
    let whole_roster = light_units.iter().fold(Slots::none(), |spent, unit| spent.plus(unit));
    let mut raw_packs: Vec<Vec<usize>> = Vec::new();
    let completed = if light_units.iter().map(|unit| unit.size).sum::<f64>() <= members_limit
        && members_room.admits(whole_roster)
    {
        if !light_units.is_empty() {
            raw_packs.push((0..light_units.len()).collect());
        }
        true
    } else {
        let mut node_budget = ENUM_NODE_BUDGET;
        enumerate_maximal_packs(
            0,
            &mut Vec::new(),
            0.0,
            Slots::none(),
            &light_units,
            members_limit,
            members_room,
            &mut node_budget,
            &mut raw_packs,
        )
    };
    let enumeration_truncated = !completed || raw_packs.len() > MAX_PACKS;
    raw_packs.truncate(MAX_PACKS);
    let mut packs: Vec<BTreeSet<usize>> =
        raw_packs.iter().map(|pack| pack.iter().copied().collect()).collect();
    // Deterministic order: larger packs first, then by total size, then by membership.
    //
    // Pack order carries no meaning to llama-swap, which treats every declared set
    // alike, so the only thing it has to be is *stable*. Comparing raw sums was not:
    // two packs whose totals differ by hundredths of a GB traded places whenever a
    // re-measure moved either of them by that much, which renamed both and made
    // `drift` report an out-of-sync matrix that was in fact identical. Observed on a
    // 229-set roster where a full re-measure changed exactly two packs, and changed
    // them only into each other.
    //
    // So the size compare is quantised to 0.1 GB, an order of magnitude above the
    // sampler's own quiet threshold (`measure::STABILIZE_EPS`), and membership breaks
    // the remaining ties. Two packs that are genuinely the same size now always order
    // the same way, whatever the sensor did that day.
    let pack_size = |pack: &BTreeSet<usize>| -> i64 {
        let total: f64 = pack.iter().map(|&position| light_units[position].size).sum();
        (total * 10.0).round() as i64
    };
    let pack_members = |pack: &BTreeSet<usize>| -> Vec<&str> {
        pack.iter().map(|&position| units[light_indices[position]].key.as_str()).collect()
    };
    packs.sort_by(|left, right| {
        right
            .len()
            .cmp(&left.len())
            .then_with(|| pack_size(left).cmp(&pack_size(right)))
            .then_with(|| pack_members(left).cmp(&pack_members(right)))
    });

    // A set's host cost, or `None` when the host is not being checked: the floor the
    // box holds anyway, plus each resident model's own host cost.
    let host_footprint = |members: f64| -> Option<f64> {
        host.map(|host| host.baseline + members)
    };

    // A unit is referenced by its `g_` helper when it alternates, else by its bare id.
    let unit_reference = |unit: &Unit| -> String {
        if unit.ids.len() > 1 {
            format!("+g_{}", unit.key)
        } else {
            unit.ids[0].clone()
        }
    };

    // ---- the image choices that fit beside a unit ----
    //
    // Every image unit can be resident as a whole, and an alternation can also be
    // resident *narrowed* to its members up to some size: a group sized by one large
    // member would otherwise keep every other member out of a set the large one does
    // not fit in. Beside each LLM pack the builder then declares every maximal choice
    // of those options that fits, since llama-swap treats any subset of a declared set
    // as valid and the maximal choices are therefore all it needs to be told.
    let image_options: Vec<Vec<ImageOption>> = image_units
        .iter()
        .map(|unit| image_unit_options(unit, &image_models, unit_reference(unit)))
        .collect();
    let image_choices_truncated = std::cell::Cell::new(false);
    let image_choices = |free: f64, room: Slots| -> Vec<Vec<&ImageOption>> {
        let (choices, truncated) = maximal_image_choices(&image_options, free, room);
        if truncated {
            image_choices_truncated.set(true);
        }
        choices
    };

    // ---- emit ----
    let mut sets: Vec<EmittedSet> = Vec::new();
    // The LLM pack or heavy unit each emitted set declares, by set name: one pack
    // with several image choices is several sets, and still one pack.
    let mut pack_of: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut heavy_of: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut warnings: Vec<String> = Vec::new();

    // Enumeration overflow → fail over via `on_overflow`: `group` (default) keeps the
    // bounded packs and warns
    // loudly to group the roster (a safe under-declaration - a smaller matrix never
    // OOMs, Principle #1); `error` refuses. Symmetric with guard 2 below.
    if enumeration_truncated {
        match policy.on_overflow {
            OnOverflow::Group => warnings.push(format!(
                "the light-unit roster ({} units) produces too many co-residency combinations to \
                 enumerate exhaustively - emitted {} maximal packs and stopped (a safe \
                 under-declaration; a smaller matrix never OOMs). Reduce it by collapsing models \
                 into mutually exclusive units in `[groups]`, or capping set size with \
                 `max_models_per_set`, or set `on_overflow = \"error\"` to refuse.",
                light_indices.len(),
                packs.len()
            )),
            OnOverflow::Error => bail!(
                "the light-unit roster ({} units) produces too many co-residency combinations to \
                 enumerate; reduce it with `[groups]` or `max_models_per_set` (or allow a \
                 truncated matrix with `on_overflow = \"group\"`)",
                light_indices.len()
            ),
        }
    }

    // aux ride-along pool
    if !aux_models.is_empty() {
        let expr = aux_models
            .iter()
            .map(|model| model.id.clone())
            .collect::<Vec<_>>()
            .join(" & ");
        sets.push(EmittedSet {
            name: "aux".to_string(),
            expr,
            comment: format!("ride-along ({aux_cost:.1} GB)"),
            footprint: baseline + aux_cost,
            host_footprint: host_footprint(aux_host),
            host_cache_gb: aux_cache_gb,
            host_cache_holders: aux_cache_holders,
            fanout: 1,
        });
    }

    // helper set per alternating unit, image pool included: a set referenced as
    // `+g_<key>` has to exist, or the emitted block dangles.
    for unit in light_indices.iter().map(|&index| &units[index]).chain(image_units.iter()) {
        if unit.ids.len() > 1 {
            sets.push(EmittedSet {
                name: format!("g_{}", unit.key),
                expr: unit.expr(),
                comment: format!("{:.1} GB (max variant)", unit.size),
                footprint: baseline + unit.size + aux_cost,
                host_footprint: host_footprint(unit.host_size.unwrap_or(0.0) + aux_host),
                host_cache_gb: unit.cache_gb + aux_cache_gb,
                host_cache_holders: unit.cache_slots + aux_cache_holders,
                fanout: unit.fanout(),
            });
        }
    }

    // images pool
    // The whole image pool, as far as the caps allow. A grouped pool is one
    // alternation and therefore one slot, which is what makes "one diffusion server
    // at a time" expressible.
    let whole_pool = image_choices(f64::INFINITY, slot_cap.minus(aux_slots))
        .into_iter()
        .next()
        .unwrap_or_default();
    if !whole_pool.is_empty() {
        let images_joined = whole_pool
            .iter()
            .map(|option| option.reference.clone())
            .collect::<Vec<_>>()
            .join(" & ");
        sets.push(EmittedSet {
            name: "images".to_string(),
            expr: format!("{images_joined}{aux_ref}"),
            comment: "any image subset + aux".to_string(),
            footprint: baseline + aux_cost + riding_size(&whole_pool),
            host_footprint: host_footprint(aux_host + riding_host(&whole_pool)),
            host_cache_gb: aux_cache_gb + riding_cache_gb(&whole_pool),
            host_cache_holders: aux_cache_holders + riding_cache_slots(&whole_pool),
            fanout: riding_fanout(&whole_pool),
        });
    }

    // packs, each declared with every maximal image choice that fits beside it
    //
    // A pack is maximal in *LLM units*, which does not mean the ceiling is full: a
    // pack of two 20 GB models on a 100 GB box has room for an image server. Because
    // llama-swap treats any subset of a declared set as valid, the images go into
    // the pack's own expression rather than into a set of their own: declaring
    // `a & b & img` licenses `a & b` too. A pack with room for several different
    // image choices gets one set per choice, `pack<N>` for the first and
    // `pack<N>_<k>` for the rest.
    //
    // The images take the headroom the LLM knapsack left; they are not knapsacked
    // jointly with the LLM units, so this will not trade an LLM away to fit two
    // images. That trade is the union enumeration on the roadmap.
    for (position, pack) in packs.iter().enumerate() {
        let unit_indices: Vec<usize> = pack.iter().map(|&light_position| light_indices[light_position]).collect();
        let references: Vec<String> = unit_indices.iter().map(|&index| unit_reference(&units[index])).collect();
        let members_total: f64 = unit_indices.iter().map(|&index| units[index].size).sum();
        let members_host: f64 =
            unit_indices.iter().map(|&index| units[index].host_size.unwrap_or(0.0)).sum();
        let members_cache_gb: f64 = unit_indices.iter().map(|&index| units[index].cache_gb).sum();
        let members_cache_slots: usize =
            unit_indices.iter().map(|&index| units[index].cache_slots).sum();
        let members_fanout: usize = unit_indices.iter().map(|&index| units[index].fanout()).product();
        let members_slots = unit_indices
            .iter()
            .fold(aux_slots, |spent, &index| spent.plus(&units[index]));
        let names: Vec<&str> = unit_indices.iter().map(|&index| units[index].key.as_str()).collect();
        let choices = image_choices(
            ceiling - baseline - members_total - aux_cost,
            slot_cap.minus(members_slots),
        );
        for (choice, riding) in choices.iter().enumerate() {
            let expr = format!("{}{}{aux_ref}", references.join(" & "), riding_suffix(riding));
            let footprint = baseline + members_total + aux_cost + riding_size(riding);
            let images_note = match riding.len() {
                0 => String::new(),
                count => format!(" + {count} imgs"),
            };
            let base = format!("pack{}", position + 1);
            pack_of.insert(choice_name(&base, choice), base.clone());
            sets.push(EmittedSet {
                name: choice_name(&base, choice),
                expr,
                comment: format!("{footprint:.1} GB: {}{images_note}", names.join("+")),
                footprint,
                host_footprint: host_footprint(members_host + aux_host + riding_host(riding)),
                host_cache_gb: members_cache_gb + aux_cache_gb + riding_cache_gb(riding),
                host_cache_holders: members_cache_slots
                    + aux_cache_holders
                    + riding_cache_slots(riding),
                fanout: members_fanout * riding_fanout(riding),
            });
        }
    }

    // one light unit + each maximal image choice that fits beside it
    for &index in &light_indices {
        let unit = &units[index];
        let free = ceiling - baseline - unit.size - aux_cost;
        let choices = image_choices(free, slot_cap.minus(aux_slots.plus(unit)));
        for (choice, riding) in choices.iter().filter(|riding| !riding.is_empty()).enumerate() {
            sets.push(EmittedSet {
                name: choice_name(&format!("llmimg_{}", unit.key), choice),
                expr: format!("{}{}{aux_ref}", unit_reference(unit), riding_suffix(riding)),
                comment: format!("{} + {} imgs", unit.key, riding.len()),
                footprint: baseline + unit.size + aux_cost + riding_size(riding),
                host_footprint: host_footprint(
                    unit.host_size.unwrap_or(0.0) + aux_host + riding_host(riding),
                ),
                host_cache_gb: unit.cache_gb + aux_cache_gb + riding_cache_gb(riding),
                host_cache_holders: unit.cache_slots + aux_cache_holders + riding_cache_slots(riding),
                fanout: unit.fanout() * riding_fanout(riding),
            });
        }
    }

    // heavies: a heavy runs WITH aux if it fits, else ALONE (it evicts aux too);
    // a model larger than the whole budget can't run at all and is excluded.
    let mut excluded: Vec<String> = Vec::new();
    for &index in &heavy_indices {
        let unit = &units[index];
        if baseline + unit.size > ceiling {
            excluded.extend(unit.ids.iter().cloned());
            warnings.push(format!(
                "`{}` ({:.1} GB) exceeds the ceiling {:.1} GB: excluded (can't run)",
                unit.key, unit.size, ceiling
            ));
            continue;
        }
        let with_aux = has_aux && baseline + unit.size + aux_cost <= ceiling;
        let reserved = if with_aux { aux_cost } else { 0.0 };
        let heavy_spent = if with_aux { aux_slots.plus(unit) } else { Slots::none().plus(unit) };
        let aux_suffix = if with_aux { " & +aux" } else { "" };
        // Only blame aux when aux actually exists but this heavy can't fit with it.
        if has_aux && !with_aux {
            warnings.push(format!(
                "heavy `{}` is too large to co-reside with aux ({aux_cost:.1} GB) - it runs alone",
                unit.key
            ));
        }
        let aux_note = if has_aux && !with_aux { ", no aux" } else { "" };
        let choices =
            image_choices(ceiling - baseline - unit.size - reserved, slot_cap.minus(heavy_spent));
        for (choice, riding) in choices.iter().enumerate() {
            let base = format!("heavy_{}", unit.key);
            heavy_of.insert(choice_name(&base, choice), base.clone());
            sets.push(EmittedSet {
                name: choice_name(&base, choice),
                expr: format!("{}{}{}", unit.expr(), riding_suffix(riding), aux_suffix),
                comment: format!("{:.1} GB + {} imgs{aux_note}", unit.size, riding.len()),
                footprint: baseline + unit.size + reserved + riding_size(riding),
                host_footprint: host_footprint(
                    unit.host_size.unwrap_or(0.0)
                        + if with_aux { aux_host } else { 0.0 }
                        + riding_host(riding),
                ),
                host_cache_gb: unit.cache_gb
                    + if with_aux { aux_cache_gb } else { 0.0 }
                    + riding_cache_gb(riding),
                host_cache_holders: unit.cache_slots
                    + if with_aux { aux_cache_holders } else { 0 }
                    + riding_cache_slots(riding),
                fanout: unit.fanout() * riding_fanout(riding),
            });
        }
    }

    if image_choices_truncated.get() {
        warnings.push(format!(
            "an LLM set has room for more than {MAX_IMAGE_CHOICES} different choices of image \
             models; the first {MAX_IMAGE_CHOICES} are declared (a safe under-declaration). \
             Collapse image models into a `[groups]` entry to declare them all"
        ));
    }

    // ---- evict_costs: which model the solver keeps when it has to choose ----
    // llama-swap answers a request by picking the declared set that minimizes the
    // summed cost of the running models it would evict. Leave the costs uniform and
    // that comparison is a body count, so a pile of idle image servers outvotes the
    // model in active use. The tiers therefore rank by model TYPE, ordered by what it
    // costs to get each back (tts-proxy < stt < embed < rerank < image < llm), with
    // the llm tier derived from the image pool it has to outweigh (ARCHITECTURE §4.7).
    // Every model carries one, not just the non-default tiers, so the block states what
    // the solver will do rather than leaving it to be re-derived.
    let costs = &policy.evict_costs;
    let image_pool: u64 = image_models
        .iter()
        .map(|model| costs.of(&model.id, model.model_type, 0) as u64)
        .sum();
    // A pinned `llm` tier bypasses the derivation, and nothing was checking that it
    // still clears the pool it exists to clear. Below it, the solver evicts a
    // conversational model to keep image servers nothing has touched, which is the
    // one behaviour the derived tier is for.
    if let Some(pinned) = costs.llm {
        if u64::from(pinned) <= image_pool && image_pool > 0 {
            warnings.push(format!(
                "`[evict_costs] llm = {pinned}` does not outweigh the image pool, which sums to \
                 {image_pool}: llama-swap minimises the summed cost of what it evicts, so it \
                 will drop a conversational model rather than {} idle image server(s). Raise it \
                 above {image_pool}, lower `image`, or unset `llm` to let it derive",
                image_models.len()
            ));
        }
    }
    let mut evict_costs: Vec<(String, u32)> = Vec::new();
    for model in models {
        // Nothing can evict what cannot load.
        if excluded.contains(&model.id) {
            continue;
        }
        // Keyed on what the model IS, not on which pool `[roles]` put it in: a
        // demoted embedder is still an embedder, and reloading it still takes two
        // seconds. Pricing it as an LLM because it left `aux` was the bug.
        evict_costs.push((model.id.clone(), costs.of(&model.id, model.model_type, image_pool)));
    }
    let unknown: Vec<&str> = costs
        .models
        .keys()
        .map(String::as_str)
        .filter(|id| !models.iter().any(|model| model.id == *id))
        .collect();
    if !unknown.is_empty() {
        warnings.push(format!(
            "`[evict_costs.models]` names {} model id(s) the matrix has no cost for: {}. Check \
             the spelling, or whether the model is unmeasured or excluded",
            unknown.len(),
            name_list(&unknown)
        ));
    }

    // ---- guard 1: the fit invariant (Principle #1) - always fatal ----
    for set in &sets {
        if set.footprint > ceiling + 1e-6 {
            bail!(
                "internal error: emitted set `{}` is {:.2} GB > ceiling {:.2} GB, refusing to \
                 emit an unsafe matrix",
                set.name,
                set.footprint,
                ceiling
            );
        }
    }

    // ---- drop sets another set already covers ----
    // llama-swap treats any subset of a declared set as valid, so a set whose every
    // combination another set also allows declares nothing: one line of config that
    // says nothing, and one more line in every diff. A single-unit pack carrying the
    // images that fit is the usual case, covering that unit's `llmimg_` set. A set
    // another set references by `+name` is never dropped, or the block would dangle.
    let referenced: BTreeSet<String> = sets
        .iter()
        .flat_map(|set| expr_tokens(&set.expr).filter_map(|token| token.strip_prefix('+')))
        .map(str::to_string)
        .collect();
    let expanded: Vec<Vec<BTreeSet<String>>> = sets.iter().map(|set| set_terms(&sets, set)).collect();
    // Every id a set can name, as a bitmask over the roster: a set can only cover one
    // whose ids it all names, which rules out almost every pair before the matching.
    let roster: Vec<&String> = {
        let mut ids: Vec<&String> = expanded.iter().flatten().flatten().collect();
        ids.sort();
        ids.dedup();
        ids
    };
    let words = roster.len().div_ceil(64).max(1);
    let masks: Vec<Vec<u64>> = expanded
        .iter()
        .map(|terms| {
            let mut mask = vec![0_u64; words];
            for id in terms.iter().flatten() {
                let bit = roster.binary_search(&id).unwrap_or(0);
                mask[bit / 64] |= 1 << (bit % 64);
            }
            mask
        })
        .collect();
    let names_all = |big: usize, small: usize| {
        masks[small].iter().zip(&masks[big]).all(|(small, big)| small & !big == 0)
    };
    let mut dropped = vec![false; sets.len()];
    for index in 0..sets.len() {
        if referenced.contains(&sets[index].name) {
            continue;
        }
        let covered = (0..sets.len()).any(|other| {
            other != index
                && !dropped[other]
                && expanded[other].len() >= expanded[index].len()
                && names_all(other, index)
                && covers(&expanded[other], &expanded[index])
                // Two sets that cover each other declare the same thing: keep the first.
                && !(other > index && covers(&expanded[index], &expanded[other]))
        });
        dropped[index] = covered;
    }
    let mut position = 0;
    sets.retain(|_| {
        let keep = !dropped[position];
        position += 1;
        keep
    });

    // ---- guard 4: the cardinality caps ----
    // Computed from the emitted expressions rather than carried along from the
    // enumeration, so it is an independent check of the same claim: `set_member_ids`
    // expands helpers and takes one member per alternation, which is exactly what
    // llama-swap holds resident.
    let cost_of: std::collections::HashMap<&str, (usize, usize)> = models
        .iter()
        .map(|model| {
            (
                model.id.as_str(),
                (usize::from(model.occupies_slot), usize::from(model.holds_cache)),
            )
        })
        .collect();
    let mut largest = Slots::none();
    for set in &sets {
        let spent = set_member_ids(&sets, set).iter().fold(Slots::none(), |spent, id| {
            let (models, caches) = cost_of.get(id.as_str()).copied().unwrap_or((1, 0));
            Slots { models: spent.models + models, caches: spent.caches + caches }
        });
        if !slot_cap.admits(spent) {
            bail!(
                "internal error: emitted set `{}` holds {} models ({} of them cache-holders), \
                 over the cap of {} / {} - refusing to emit a set the policy forbids",
                set.name,
                spent.models,
                spent.caches,
                render_cap(slot_cap.models),
                render_cap(slot_cap.caches)
            );
        }
        largest = Slots {
            models: largest.models.max(spent.models),
            caches: largest.caches.max(spent.caches),
        };
    }
    let caps = slot_cap.is_capped().then_some(SetCaps {
        max_models: policy.max_models_per_set,
        max_cache_holders: policy.max_cache_holders_per_set,
        largest_models: largest.models,
        largest_cache_holders: largest.caches,
    });

    // ---- guard 3: the host-RAM budget ----
    // A second, independent budget. The GPU fit is untouched by what happens here:
    // what is at stake is the box's OOM killer picking the largest RSS, which is a
    // llama-server, and presenting as an unexplained upstream death rather than as
    // anything the matrix reports. `warn` is the default because one term of the
    // host sum is a declared cap rather than a measurement (see `OnHostOverflow`).
    let mut host_over: Vec<HostOver> = Vec::new();
    let mut host_over_shape: Option<HostOverShape> = None;
    let mut host_cram_gb: Option<f64> = None;
    if let Some(host_ceiling) = host_ceiling {
        let host_of_id: std::collections::HashMap<&str, f64> =
            models.iter().map(|model| (model.id.as_str(), host_of(model))).collect();
        let host_baseline = host.map_or(0.0, |host| host.baseline);
        let mut all_members: Vec<Vec<String>> = Vec::new();
        for set in &sets {
            let Some(needed) = set.host_footprint.filter(|needed| *needed > host_ceiling) else {
                continue;
            };
            let mut members: Vec<(String, f64)> = set_member_ids(&sets, set)
                .into_iter()
                .map(|id| {
                    let cost = host_of_id.get(id.as_str()).copied().unwrap_or(0.0);
                    (id, cost)
                })
                .collect();
            members.sort_by(|left, right| {
                right.1.partial_cmp(&left.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            all_members.push(members.iter().map(|(id, _)| id.clone()).collect::<Vec<_>>());
            host_over.push(HostOver {
                set: set.name.clone(),
                needed: round2(needed),
                baseline: round2(host_baseline),
                measured: round2(needed - host_baseline - set.host_cache_gb),
                caches: round2(set.host_cache_gb),
                holders: set.host_cache_holders,
                top: members.into_iter().take(3).map(|(id, gb)| (id, round2(gb))).collect(),
            });
        }
        // What they have in common, which is what an operator can act on when there
        // are two hundred of them.
        if let Some(first) = host_over.first() {
            // Intersect over EVERY member, not the three shown: a model in all of them
            // that never ranks top-three is exactly the one worth naming, and one that
            // tops a single set is not.
            let mut always: Vec<String> = all_members.first().cloned().unwrap_or_default();
            for members in &all_members {
                always.retain(|id| members.contains(id));
            }
            // …then drop the aux ride-alongs. They are in every over set because they
            // are reserved in every set, full stop, which distinguishes nothing. What
            // is wanted is what the over ones have that the others do not.
            always.retain(|id| !aux_models.iter().any(|model| model.id == *id));
            let holders = first.holders;
            host_over_shape = Some(HostOverShape {
                sets: host_over.len(),
                common_holders: host_over
                    .iter()
                    .all(|entry| entry.holders == holders)
                    .then_some(holders),
                always_present: always,
                needed_min: host_over
                    .iter()
                    .map(|entry| entry.needed)
                    .fold(f64::INFINITY, f64::min),
                needed_max: host_over
                    .iter()
                    .map(|entry| entry.needed)
                    .fold(f64::NEG_INFINITY, f64::max),
            });
        }
        // The largest uniform `-cram` that would bring every over-budget set under the
        // ceiling. Per set: everything except the prompt caches is fixed, so the
        // allowance is what is left divided by how many caches the set holds, and the
        // binding set is the tightest of them.
        //
        // This counts every cache holder, not only the ones whose size the policy
        // assumed. Counting only assumed ones meant that declaring `-cram` anywhere
        // made the whole prescription report "no `-cram` value fixes this" - telling
        // the one operator who had already acted on the advice that the advice no
        // longer applied. A declared cap is exactly as adjustable as an assumed one.
        let mut cram_gb: Option<f64> = None;
        let mut unfixable = false;
        for set in sets.iter().filter(|set| {
            set.host_footprint.is_some_and(|needed| needed > host_ceiling)
        }) {
            if set.host_cache_holders == 0 {
                unfixable = true;
                continue;
            }
            let holders = set.host_cache_holders as f64;
            let fixed = set.host_footprint.unwrap_or(0.0) - set.host_cache_gb;
            let allowance = (host_ceiling - fixed) / holders;
            cram_gb = Some(cram_gb.map_or(allowance, |tightest: f64| tightest.min(allowance)));
        }
        // A suggestion is only a suggestion if it is a value someone can set.
        let cram_gb = cram_gb.filter(|gb| *gb > 0.0 && !unfixable);
        host_cram_gb = cram_gb;

        if !host_over.is_empty() {
            // The *shape*, not a roll-call. Eight arbitrary set names followed by
            // "and 200 more" is the least useful truncation available: the names are
            // interchangeable and the pattern is the information.
            let listed = match &host_over_shape {
                Some(shape) => {
                    let mut said = format!("{:.1} to {:.1} GB", shape.needed_min, shape.needed_max);
                    if let Some(holders) = shape.common_holders {
                        said.push_str(&format!(", every one of them holding {holders} prompt cache(s)"));
                    }
                    if !shape.always_present.is_empty() {
                        said.push_str(&format!(
                            ", and {} in all of them",
                            name_list(&shape.always_present)
                        ));
                    }
                    said
                }
                None => String::new(),
            };
            // Gufo LLMs size the same cache under their own flag, in bytes.
            let gufo_note = match cram_gb {
                Some(gb)
                    if models
                        .iter()
                        .any(|model| model.holds_cache && model.cache_flag == "--cache-ram-bytes") =>
                {
                    format!(
                        " On a Gufo LLM the same cap is `--cache-ram-bytes {}`.",
                        cram_mib(gb) * 1024 * 1024
                    )
                }
                _ => String::new(),
            };
            let advice = format!(
                "{} of the {} declared sets cost more HOST RAM than the {host_ceiling:.1} GB \
                 ceiling, {listed}. The GPU fit is unaffected; the risk is the host OOM killer picking a \
                 llama-server, which presents as an unexplained upstream death. {}",
                host_over.len(),
                sets.len(),
                match cram_gb {
                    // The whole point of computing it: a prescription, not a diagnosis.
                    // Says "uniform floor" rather than just naming a number: the
                    // number solves one equation with one unknown, so it prices every
                    // llama.cpp server alike, and an aux server that cannot fill a
                    // cache is where the cheap headroom actually is.
                    Some(gb) => format!(
                        "`-cram {}` on every llama-server entry brings all of them under it \
                         (llama.cpp's default is 8192 MiB per process, taken whether or not \
                         the flag appears). That is a uniform FLOOR, not the best available: \
                         `-cram` is per entry, and pinning servers that cannot fill a cache \
                         (embed, rerank) to a few hundred MiB leaves the chat models far more \
                         than this. Size from `GET /api/metrics/activity`, then rebuild for a \
                         new number. Or raise `host_budget`, or set \
                         `on_host_overflow = \"exclude\"` to leave those sets out",
                        cram_mib(gb)
                    ) + &gufo_note,
                    None =>
                        "No `-cram` value fixes this: the overrun is in memory that was \
                         measured, not in the prompt caches. Declare fewer co-resident models \
                         (`[groups]`, or `max_cache_holders_per_set`), raise `host_budget`, \
                         or set \
                         `on_host_overflow = \"exclude\"` to leave those sets out"
                            .to_string(),
                }
            );
            match policy.on_host_overflow {
                OnHostOverflow::Error => bail!("{advice}"),
                OnHostOverflow::Exclude => {
                    let names: Vec<String> =
                        host_over.iter().map(|entry| entry.set.clone()).collect();
                    sets.retain(|set| !names.contains(&set.name));
                    warnings.push(format!("{advice} (excluded)"));
                }
                OnHostOverflow::Warn => warnings.push(advice),
            }
        }
    }

    let distinct = |of: &std::collections::HashMap<String, String>| {
        sets.iter().filter_map(|set| of.get(&set.name)).collect::<BTreeSet<_>>().len()
    };
    let n_packs = distinct(&pack_of);
    let n_heavies = distinct(&heavy_of);
    Ok(MatrixPlan {
        vars: Vec::new(),
        evict_costs,
        sets,
        warnings,
        excluded,
        // Filled by `resolve_plan`, which is the layer that reads the store: the pure
        // builder is handed footprints and has no notion of their provenance.
        unconfirmed: Vec::new(),
        hand_set: Vec::new(),
        cheaper: Vec::new(),
        unvalidated: false,
        baseline,
        budget,
        margin: policy.margin,
        ceiling,
        aux_cost,
        n_packs,
        n_heavies,
        caps,
        host_ceiling,
        // Filled by `resolve_plan` when it is the reason the check did not run.
        host_skipped: None,
        host_over,
        host_over_shape,
        host_cram_gb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::cache::{BoxMeta, Measurement, ModelStore};
    use crate::param_hash::param_hash;

    const EMBED_CMD: &str = "/app/llama-server -m /models/e.gguf --embedding -c 8192";
    const CHAT_CMD: &str = "/app/llama-server -m /models/chat.gguf -ngl 99 -c 4096";
    const IMG_CMD: &str = "/opt/sdcpp/bin/sd-server --diffusion-model /sd/u.gguf";

    /// A working directory holding a llama-swap config plus a measurement store, where
    /// `unconfirmed` names the ids whose entries carry no allocation confirmation.
    fn store_and_config(dir: &std::path::Path, unconfirmed: &[&str]) -> (String, Store) {
        let config_path = dir.join("config.yaml");
        std::fs::write(
            &config_path,
            format!(
                "models:\n  \"embed\":\n    cmd: \"{EMBED_CMD}\"\n  \"chat\":\n    cmd: \
                 \"{CHAT_CMD}\"\n  \"img\":\n    cmd: \"{IMG_CMD}\"\n"
            ),
        )
        .unwrap();

        let store = Store::new(dir.join("measurements"));
        store
            .write_box(&BoxMeta {
                baseline: 0.16,
                detected_total: Some(100.0),
                ..Default::default()
            })
            .unwrap();
        for (id, cmd, model_type, d_total) in [
            ("embed", EMBED_CMD, "embed", 7.0),
            ("chat", CHAT_CMD, "llm", 30.0),
            ("img", IMG_CMD, "image", 8.87),
        ] {
            let mut measurements = indexmap::IndexMap::new();
            measurements.insert(
                param_hash(cmd),
                Measurement {
                    status: "ok".to_string(),
                    d_total,
                    load_s: 10.0,
                    allocation_confirmed: Some(!unconfirmed.contains(&id)),
                    ..Default::default()
                },
            );
            store
                .write_model(
                    id,
                    &ModelStore {
                        model_type: model_type.to_string(),
                        file: None,
                        measurements,
                    },
                )
                .unwrap();
        }
        (config_path.display().to_string(), store)
    }

    fn budgeted(on_unconfirmed: OnUnconfirmed) -> Policy {
        Policy {
            budget: Some(100.0),
            on_unconfirmed,
            ..Policy::default()
        }
    }

    /// A non-empty `[roles] aux` REPLACES the type derivation. Without this, the
    /// only expressible change is adding a model to the pool, and the case operators
    /// actually need - dropping a big, rarely-used embed/rerank model out of `aux` so
    /// its footprint stops being reserved in every single set - is silently ignored.
    #[test]
    fn a_non_empty_roles_aux_list_can_remove_a_type_derived_model() {
        let dir = tempfile::tempdir().unwrap();
        let (config_path, store) = store_and_config(dir.path(), &[]);

        let mut policy = budgeted(OnUnconfirmed::Warn);
        policy.roles.aux = vec!["chat".to_string()]; // deliberately NOT the embed model

        let plan = resolve_plan(&config_path, &policy, None, &store).unwrap();
        let aux = plan
            .sets
            .iter()
            .find(|set| set.name == "aux")
            .expect("an aux set is still emitted");

        assert!(
            aux.expr.contains("chat"),
            "the explicit list promotes `chat` into aux: {}",
            aux.expr
        );
        assert!(
            !aux.expr.contains("embed"),
            "and it must DEMOTE the type-derived `embed`, which the old additive \
             `override || derived` form could never do: {}",
            aux.expr
        );
    }

    /// The default path must be untouched: an absent/empty table still derives roles
    /// from model type, so existing configs keep their behaviour.
    #[test]
    fn an_empty_roles_table_still_derives_aux_from_model_type() {
        let dir = tempfile::tempdir().unwrap();
        let (config_path, store) = store_and_config(dir.path(), &[]);

        let plan =
            resolve_plan(&config_path, &budgeted(OnUnconfirmed::Warn), None, &store).unwrap();
        let aux = plan
            .sets
            .iter()
            .find(|set| set.name == "aux")
            .expect("aux is derived with no override");

        assert!(aux.expr.contains("embed"), "derived from type: {}", aux.expr);
        assert!(!aux.expr.contains("chat"), "an llm is not aux: {}", aux.expr);
    }

    /// Under the default `warn` the footprint is still packed, so the warning has to
    /// carry the risk: which models are unconfirmed *and* which declared sets they
    /// put in doubt.
    #[test]
    fn an_unconfirmed_footprint_is_named_along_with_the_sets_it_taints() {
        let dir = tempfile::tempdir().unwrap();
        let (config_path, store) = store_and_config(dir.path(), &["img"]);

        let plan = resolve_plan(&config_path, &budgeted(OnUnconfirmed::Warn), None, &store).unwrap();

        assert_eq!(plan.unconfirmed, vec!["img".to_string()]);
        assert!(
            plan.sets.iter().any(|set| set.expr.contains("img")),
            "`warn` keeps packing it"
        );
        let warning = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("without confirming"))
            .expect("an unconfirmed footprint must warn");
        assert!(warning.contains("img"), "{warning}");
        let dependents = sets_naming(&plan.sets, &plan.unconfirmed);
        assert!(!dependents.is_empty(), "the image sets depend on it");
        for set in dependents {
            assert!(warning.contains(&set), "set {set} missing from: {warning}");
        }
    }

    /// aux rides along in every set, so one unconfirmed aux model puts the whole
    /// matrix in doubt - reached only through the `+aux` indirection.
    #[test]
    fn an_unconfirmed_aux_footprint_taints_every_set() {
        let dir = tempfile::tempdir().unwrap();
        let (config_path, store) = store_and_config(dir.path(), &["embed"]);

        let plan = resolve_plan(&config_path, &budgeted(OnUnconfirmed::Warn), None, &store).unwrap();
        let warning = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("without confirming"))
            .expect("an unconfirmed footprint must warn");
        // Aux rides along in everything, so the honest summary is that every set is
        // affected, said once. Spelling out a couple of hundred pack names is not
        // information: it is unreadable, and `matrix::render` copies the warning into
        // config.yaml as one comment line.
        // A short list is spelled out, and every set is on it: aux rides along in
        // all of them, so the indirect `+aux` dependency has to be followed. (Past
        // NAMES_SHOWN the same warning switches to a ratio, which the roster here is
        // too small to reach; see `a_warning_names_a_few_and_counts_the_rest`.)
        for set in &plan.sets {
            assert!(warning.contains(&set.name), "set {} missing from: {warning}", set.name);
        }
    }

    /// A warning names a few and counts the rest. The bound is the point: the
    /// unbounded form put every pack name into a config.yaml comment.
    #[test]
    fn a_warning_names_a_few_and_counts_the_rest() {
        let names: Vec<String> = (1..=20).map(|index| format!("m{index}")).collect();
        let rendered = name_list(&names);
        assert!(rendered.starts_with("m1, m2, m3, m4, m5, m6, m7, m8, and 12 more"), "{rendered}");
        assert!(!rendered.contains("m9"), "{rendered}");
        // Short lists are spelled out in full, and an empty one says so.
        assert_eq!(name_list(&names[..3]), "m1, m2, m3");
        assert_eq!(name_list::<String>(&[]), "none");
    }

    #[test]
    fn on_unconfirmed_exclude_drops_it_and_error_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let (config_path, store) = store_and_config(dir.path(), &["img"]);

        let plan =
            resolve_plan(&config_path, &budgeted(OnUnconfirmed::Exclude), None, &store).unwrap();
        assert!(plan.excluded.contains(&"img".to_string()));
        for set in &plan.sets {
            assert!(!set.expr.contains("img"), "excluded model appears in {}", set.name);
        }
        // The other two models still build normally.
        assert!(plan.sets.iter().any(|set| set.expr.contains("chat")));

        assert!(
            resolve_plan(&config_path, &budgeted(OnUnconfirmed::Error), None, &store).is_err(),
            "`error` must refuse rather than emit"
        );
    }

    /// The cheap invariant, at build time: a stored footprint below the weights it
    /// loads is surfaced even though it is confirmed and packed.
    #[test]
    fn a_footprint_below_its_weights_on_disk_is_flagged() {
        let dir = tempfile::tempdir().unwrap();
        let (config_path, store) = store_and_config(dir.path(), &[]);
        // Same shape as the reported failure: 8.87 GB recorded against 16.55 GB of
        // weight files (0.54), but confirmed, so only the floor can catch it.
        let mut measurements = indexmap::IndexMap::new();
        measurements.insert(
            param_hash(IMG_CMD),
            Measurement {
                status: "ok".to_string(),
                d_total: 8.87,
                load_s: 12.0,
                allocation_confirmed: Some(true),
                weights_gb: Some(16.55),
                ..Default::default()
            },
        );
        store
            .write_model(
                "img",
                &ModelStore {
                    model_type: "image".to_string(),
                    file: None,
                    measurements,
                },
            )
            .unwrap();

        let plan = resolve_plan(&config_path, &budgeted(OnUnconfirmed::Warn), None, &store).unwrap();
        assert!(plan.unconfirmed.is_empty(), "this entry is confirmed");
        assert!(
            plan.warnings.iter().any(|warning| warning.contains("`img` measured 8.87 GB, only 54%")),
            "expected a weights-floor warning, got {:?}",
            plan.warnings
        );
    }

    fn footprint(
        id: &str,
        model_type: ModelType,
        file: Option<&str>,
        d_total: f64,
    ) -> ModelFootprint {
        ModelFootprint {
            host_gb: None,
            cache_gb: 0.0,
            holds_cache: false,
            cache_flag: "-cram",
            occupies_slot: true,
            id: id.to_string(),
            model_type,
            primary_file: file.map(String::from),
            d_total,
        }
    }

    /// Synthetic roster exercising heavy classification, packs, images, aux, and
    /// a same-file `-nothink` twin. Asserts the core fit invariant on every set.
    fn scenario() -> Vec<ModelFootprint> {
        vec![
            footprint("embed", ModelType::Embed, Some("/e.gguf"), 7.0),
            footprint("rerank", ModelType::Rerank, Some("/r.gguf"), 7.0),
            footprint("img-a", ModelType::Image, Some("/ia.gguf"), 4.0),
            footprint("img-b", ModelType::Image, Some("/ib.gguf"), 9.0),
            footprint("small-a", ModelType::Llm, Some("/sa.gguf"), 20.0),
            footprint("small-b", ModelType::Llm, Some("/sb.gguf"), 25.0),
            footprint("mid", ModelType::Llm, Some("/mid.gguf"), 40.0),
            // twin: two ids share one weight file -> one logical unit
            footprint("twin", ModelType::Llm, Some("/twin.gguf"), 20.0),
            footprint("twin-nothink", ModelType::Llm, Some("/twin.gguf"), 20.0),
            // heavy: cannot co-reside with even the smallest other unit
            footprint("huge", ModelType::Llm, Some("/huge.gguf"), 85.0),
        ]
    }

    /// The host budget is a second, independent fit. Two 10 GB-host LLMs plus a
    /// 4 GB baseline is 24 GB against a 31.7 GB box less a 4 GB margin: fine. Three
    /// is 34 GB: not. The GPU says all three fit, and on the box that motivated this
    /// the OOM killer disagreed.
    #[test]
    fn a_pack_over_the_host_ceiling_is_named_and_can_be_excluded() {
        let with_host = |id: &str, file: &str, gpu: f64, host: f64| ModelFootprint {
            host_gb: Some(host),
            cache_gb: 8.0,
            holds_cache: true,
            cache_flag: "-cram",
            occupies_slot: true,
            id: id.to_string(),
            model_type: ModelType::Llm,
            primary_file: Some(file.to_string()),
            d_total: gpu,
        };
        let models = vec![
            with_host("a", "/a.gguf", 20.0, 10.0),
            with_host("b", "/b.gguf", 20.0, 10.0),
            with_host("c", "/c.gguf", 20.0, 10.0),
        ];
        let host = Some(HostBudget { baseline: 4.0, total: 31.7 });
        let mut policy = budgeted(OnUnconfirmed::Warn);
        policy.budget = Some(111.5);

        // warn (the default): the set is emitted, and named with the arithmetic.
        let plan = build(&BuildInput {
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 111.5,
            host,
        })
        .unwrap();
        assert_eq!(plan.host_ceiling, Some(27.7));
        // All three co-reside on the GPU, so there is one maximal pack, and it needs
        // 4 + 30 = 34 GB of host.
        assert_eq!(plan.n_packs, 1);
        let over = plan.host_over.first().expect("the pack is over the host ceiling");
        assert_eq!(over.set, "pack1");
        assert!((over.needed - 34.0).abs() < 0.01, "{}", over.needed);
        // The breakdown says *why*: a 4 GB floor, 6 GB measured, 24 GB of cache
        // across three holders. Everything an operator would otherwise recompute.
        assert!((over.baseline - 4.0).abs() < 0.01, "{}", over.baseline);
        assert!((over.caches - 24.0).abs() < 0.01, "{}", over.caches);
        assert!((over.measured - 6.0).abs() < 0.01, "{}", over.measured);
        assert_eq!(over.holders, 3);
        assert_eq!(over.top.len(), 3, "the heaviest members are named");

        // …and the shape: all of them share a holder count, and name the same models.
        let shape = plan.host_over_shape.clone().expect("a shape when anything is over");
        assert_eq!(shape.common_holders, Some(3));
        assert_eq!(shape.sets, plan.host_over.len());
        assert!(plan.sets.iter().any(|set| set.name == "pack1"), "warn still emits it");
        assert!(plan.warnings.iter().any(|warning| warning.contains("HOST RAM")));
        // The prescription, not just the diagnosis. Each of the three holds an
        // assumed 8 GB cache, so the fixed part is 4 + 3*(10-8) = 10 GB and each
        // cache may have (27.7 - 10) / 3 = 5.9 GB, which rounds DOWN to 5888 MiB.
        let cram = plan.host_cram_gb.expect("a -cram value that would fit");
        assert!((cram - 5.9).abs() < 0.01, "{cram}");
        assert!(
            plan.warnings.iter().any(|warning| warning.contains("-cram 5888")),
            "{:?}",
            plan.warnings
        );

        // exclude: the same set is left out, which is a safe under-declaration.
        policy.on_host_overflow = OnHostOverflow::Exclude;
        let excluded = build(&BuildInput {
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 111.5,
            host,
        })
        .unwrap();
        assert!(!excluded.sets.iter().any(|set| set.name == "pack1"));

        // error: refuses outright.
        policy.on_host_overflow = OnHostOverflow::Error;
        assert!(build(&BuildInput {
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 111.5,
            host,
        })
        .is_err());
    }

    /// What collapses is a shared **weight file**, not a shared lineage. Two quants
    /// are different weights and nothing physical stops a box holding both, so they
    /// stay independent units at their own footprints; merging them is a judgement
    /// about how the box should be used, which `[groups]` + `family` exists for.
    /// PRINCIPLES #4 and ARCHITECTURE §4.1 both assert this, so it is pinned here.
    #[test]
    fn quants_stay_separate_units_but_a_shared_file_collapses() {
        let models = vec![
            // Same lineage, different quant files.
            footprint("chat-q4", ModelType::Llm, Some("/chat-Q4.gguf"), 20.0),
            footprint("chat-q6", ModelType::Llm, Some("/chat-Q6.gguf"), 28.0),
            // One file, two config entries: a `-nothink` twin.
            footprint("twin", ModelType::Llm, Some("/twin.gguf"), 20.0),
            footprint("twin-nothink", ModelType::Llm, Some("/twin.gguf"), 21.0),
        ];
        let plan = build(&BuildInput {
            models: &models,
            policy: &budgeted(OnUnconfirmed::Warn),
            baseline: 0.16,
            budget: 111.5,
            host: None,
        })
        .unwrap();

        // The twin is one unit: an alternation, sized by the larger member.
        let helper = plan
            .sets
            .iter()
            .find(|set| set.name.starts_with("g_"))
            .expect("the shared-file pair collapses into a helper");
        assert!(helper.expr.contains("twin"), "{}", helper.expr);
        assert!(helper.expr.contains("twin-nothink"), "{}", helper.expr);
        assert!(helper.expr.contains('|'), "an alternation, not a co-residency: {}", helper.expr);
        assert!((helper.footprint - (0.16 + 21.0)).abs() < 0.01, "{}", helper.footprint);

        // The quants are not: exactly one helper, and a pack names both quants at once.
        assert_eq!(plan.sets.iter().filter(|set| set.name.starts_with("g_")).count(), 1);
        let pack = plan.sets.iter().find(|set| set.name == "pack1").expect("a pack");
        assert!(pack.expr.contains("chat-q4"), "{}", pack.expr);
        assert!(pack.expr.contains("chat-q6"), "{}", pack.expr);
    }

    /// `[groups]` reaches image models, which is what makes "one diffusion server at
    /// a time" expressible. Before this the pool was a flat list the grouping code
    /// never saw, so an operator who wrote the group got no group and no diagnostic.
    #[test]
    fn a_declared_group_makes_the_image_pool_mutually_exclusive() {
        let image = |id: &str, gb: f64| ModelFootprint {
            host_gb: Some(1.0),
            cache_gb: 0.0,
            holds_cache: false,
            cache_flag: "-cram",
            occupies_slot: true,
            id: id.to_string(),
            model_type: ModelType::Image,
            primary_file: Some(format!("/{id}.gguf")),
            d_total: gb,
        };
        let models =
            vec![image("flux", 21.0), image("chroma", 16.0), image("z-image", 8.0)];

        // Ungrouped: all three co-resident, 45 GB.
        let shared = build(&BuildInput {
            models: &models,
            policy: &budgeted(OnUnconfirmed::Warn),
            baseline: 0.16,
            budget: 111.5,
            host: None,
        })
        .unwrap();
        let pool = shared.sets.iter().find(|set| set.name == "images").expect("an image pool");
        assert!((pool.footprint - (0.16 + 45.0)).abs() < 0.01, "{}", pool.footprint);

        // Grouped: one at a time, sized by the largest. No `strategy` to set - a
        // declared group applies because it is declared.
        let mut policy = budgeted(OnUnconfirmed::Warn);
        policy.groups.insert(
            "images".to_string(),
            vec!["flux".into(), "chroma".into(), "z-image".into()],
        );
        let exclusive = build(&BuildInput {
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 111.5,
            host: None,
        })
        .unwrap();
        // Emitted as an alternation, sized by the largest member. With nothing else
        // on the roster, the `images` set would declare exactly what the helper
        // does, so the helper is the only set that carries it.
        let helper = exclusive
            .sets
            .iter()
            .find(|set| set.name == "g_images")
            .expect("a helper for the grouped pool");
        assert!(helper.expr.contains('|'), "{}", helper.expr);
        assert!((helper.footprint - (0.16 + 21.0)).abs() < 0.01, "{}", helper.footprint);
        assert!(!exclusive.sets.iter().any(|set| set.name == "images"), "covered by g_images");
    }

    /// The cap goes into the knapsack, not into a filter over the finished block:
    /// llama-swap treats any subset of a declared set as valid, so dropping an
    /// over-cap pack afterwards would take the smaller combinations it licensed too.
    #[test]
    fn a_cap_bounds_set_size_and_counts_the_right_things() {
        let model = |id: &str, kind: ModelType, cache: bool, slot: bool| ModelFootprint {
            host_gb: Some(1.0),
            cache_gb: if cache { 8.0 } else { 0.0 },
            holds_cache: cache,
            cache_flag: "-cram",
            occupies_slot: slot,
            id: id.to_string(),
            model_type: kind,
            primary_file: Some(format!("/{id}.gguf")),
            d_total: 10.0,
        };
        let models = vec![
            model("a", ModelType::Llm, true, true),
            model("b", ModelType::Llm, true, true),
            model("c", ModelType::Llm, true, true),
            model("d", ModelType::Llm, true, true),
            // aux: a whisper server holds no prompt cache, a proxy holds nothing and
            // occupies no slot (it is reserved overhead, like margin).
            model("whisper", ModelType::Stt, false, true),
            model("tts", ModelType::TtsProxy, false, false),
        ];
        let counts = |plan: &MatrixPlan, name: &str| {
            let set = plan.sets.iter().find(|set| set.name == name).expect(name);
            set_member_ids(&plan.sets, set).len()
        };

        // Uncapped: all four LLMs plus aux co-reside.
        let open = build(&BuildInput {
            models: &models,
            policy: &budgeted(OnUnconfirmed::Warn),
            baseline: 0.16,
            budget: 111.5,
            host: None,
        })
        .unwrap();
        assert_eq!(counts(&open, "pack1"), 6, "4 LLMs + whisper + the proxy");
        assert!(open.caps.is_none(), "no cap set, nothing to report");

        // Capped at 4 models. The proxy does not count, so aux spends 1 and three
        // LLMs fit: 3 + whisper + the uncounted proxy = 5 ids in the expression.
        let mut policy = budgeted(OnUnconfirmed::Warn);
        policy.max_models_per_set = Some(4);
        let capped = build(&BuildInput {
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 111.5,
            host: None,
        })
        .unwrap();
        assert_eq!(counts(&capped, "pack1"), 5);
        let caps = capped.caps.expect("a cap in force");
        assert_eq!(caps.max_models, Some(4));
        assert_eq!(caps.largest_models, 4, "the cap is binding");

        // Capped at 2 cache-holders. Neither whisper nor the proxy holds one, so this
        // bites only the LLMs: 2 + whisper + proxy.
        let mut policy = budgeted(OnUnconfirmed::Warn);
        policy.max_cache_holders_per_set = Some(2);
        let by_cache = build(&BuildInput {
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 111.5,
            host: None,
        })
        .unwrap();
        assert_eq!(counts(&by_cache, "pack1"), 4);
        assert_eq!(by_cache.caps.expect("a cap").largest_cache_holders, 2);
    }

    /// The derived `llm` tier exists so one conversational model outweighs the whole
    /// idle image pool. Pinning `llm` bypasses the derivation, so the guarantee has to
    /// be checked rather than assumed.
    #[test]
    fn a_pinned_llm_tier_below_the_image_pool_warns() {
        let with_llm = |pinned: Option<u32>| {
            let policy = Policy {
                evict_costs: crate::policy::EvictCosts { llm: pinned, ..Default::default() },
                ..budgeted(OnUnconfirmed::Warn)
            };
            build(&BuildInput {
                models: &scenario(),
                policy: &policy,
                baseline: 0.16,
                budget: 111.5,
                host: None,
            })
            .unwrap()
        };
        let says_pool = |plan: &MatrixPlan| {
            plan.warnings.iter().any(|warning| warning.contains("does not outweigh the image pool"))
        };

        // The scenario has two image models at the built-in tier, so the pool is 10.
        assert!(says_pool(&with_llm(Some(4))), "a pin under the pool must warn");
        assert!(says_pool(&with_llm(Some(10))), "equal is not above");
        assert!(!says_pool(&with_llm(Some(11))), "a pin above the pool is fine");
        assert!(!says_pool(&with_llm(None)), "the derived tier clears it by construction");
    }

    /// A pack is maximal in LLM units, which does not mean the ceiling is full. An
    /// image server that fits beside it rides in the pack's own expression, because
    /// llama-swap treats any subset of a declared set as valid: `a & b & img`
    /// licenses `a & b` too, so it costs no extra set and no extra fan-out.
    #[test]
    fn images_ride_along_in_a_packs_leftover_headroom() {
        let models = vec![
            footprint("small-a", ModelType::Llm, Some("/sa.gguf"), 20.0),
            footprint("small-b", ModelType::Llm, Some("/sb.gguf"), 25.0),
            footprint("img", ModelType::Image, Some("/img.gguf"), 4.0),
        ];
        let mut policy = budgeted(OnUnconfirmed::Warn);
        policy.margin = 4.0;

        // 60 GB budget: 20 + 25 + 4 = 49 fits under the 56 GB ceiling, so the image
        // belongs in the pack.
        let roomy = build(&BuildInput {
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 60.0,
            host: None,
        })
        .unwrap();
        let pack = roomy.sets.iter().find(|set| set.name == "pack1").expect("a pack");
        assert!(pack.expr.contains("small-a"), "{}", pack.expr);
        assert!(pack.expr.contains("small-b"), "{}", pack.expr);
        assert!(pack.expr.contains("img"), "{}", pack.expr);
        assert!((pack.footprint - (0.16 + 49.0)).abs() < 0.01, "{}", pack.footprint);
        // The image adds one id, never an alternative, so nothing multiplies.
        assert_eq!(pack.fanout, 1);

        // 50 GB budget: the two LLMs alone are 45 against a 46 GB ceiling, so there
        // is no room and the pack must not claim any.
        let tight = build(&BuildInput {
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 50.0,
            host: None,
        })
        .unwrap();
        let pack = tight.sets.iter().find(|set| set.name == "pack1").expect("a pack");
        assert!(!pack.expr.contains("img"), "{}", pack.expr);

        // Every emitted set still fits, images and all.
        for plan in [&roomy, &tight] {
            for set in &plan.sets {
                assert!(
                    set.footprint <= plan.ceiling + 1e-9,
                    "set `{}` is {:.2} GB over the {:.2} GB ceiling",
                    set.name,
                    set.footprint,
                    plan.ceiling
                );
            }
        }
    }

    /// Two names for one combination is a line of config that says nothing. A set
    /// another set references by `+name` is never dropped, whatever its expression.
    #[test]
    fn a_duplicate_expression_is_emitted_once() {
        let plan = build(&BuildInput {
            models: &scenario(),
            policy: &budgeted(OnUnconfirmed::Warn),
            baseline: 0.16,
            budget: 111.5,
            host: None,
        })
        .unwrap();
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for set in &plan.sets {
            assert!(seen.insert(set.expr.as_str()), "`{}` repeats `{}`", set.name, set.expr);
        }
        // The helper everything else references is still there to reference.
        assert!(plan.sets.iter().any(|set| set.name == "aux"), "lost the aux helper");
    }

    /// The build heeds what `validate` recorded. An error the margin cannot absorb
    /// means a declared combination may not fit, which is the one thing the tool
    /// exists to prevent, so it is a warning and not a footnote.
    #[test]
    fn a_measured_additivity_error_beyond_the_margin_warns() {
        use crate::cache::{AdditivityCheck, BoxMeta};

        let dir = tempfile::tempdir().unwrap();
        let (config_path, store) = store_and_config(dir.path(), &[]);
        let policy = budgeted(OnUnconfirmed::Warn); // margin 4.0

        // Never validated: stated, not warned about. It is the normal starting state.
        let plan = resolve_plan(&config_path, &policy, None, &store).unwrap();
        assert!(plan.unvalidated);
        assert!(!plan.warnings.iter().any(|warning| warning.contains("from additive")));

        let record = |error: f64| {
            let mut meta = store.read_box().unwrap();
            meta.additivity_check = Some(AdditivityCheck {
                combo: vec!["chat".into(), "embed".into()],
                predicted: 40.0,
                measured: 40.0 + error,
                error,
            });
            store.write_box(&meta).unwrap();
            resolve_plan(&config_path, &policy, None, &store).unwrap()
        };

        // Inside the margin, and the free-headroom direction: nothing to say.
        for quiet in [1.5, -2.0] {
            let plan = record(quiet);
            assert!(!plan.unvalidated);
            assert!(
                !plan.warnings.iter().any(|warning| warning.contains("from additive")),
                "error {quiet} should not warn: {:?}",
                plan.warnings
            );
        }

        // Beyond it: the margin does not absorb it, so a declared set may not fit.
        let plan = record(6.0);
        let warning = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("from additive"))
            .expect("an error past the margin must warn");
        assert!(warning.contains("+6.00"), "{warning}");
        assert!(warning.contains("at least 12.0"), "{warning}");
        let _ = BoxMeta::default();
    }

    /// A set's members are what it actually puts in memory: helper references
    /// expanded, and exactly one member taken from each `(a | b)` group, because
    /// llama-swap loads one of them and asking for both names a combination that can
    /// never exist.
    #[test]
    fn a_sets_members_expand_helpers_and_pick_one_alternative() {
        let set = |name: &str, expr: &str| EmittedSet {
            name: name.to_string(),
            expr: expr.to_string(),
            comment: String::new(),
            footprint: 0.0,
            host_footprint: None,
            host_cache_gb: 0.0,
            host_cache_holders: 0,
            fanout: 1,
        };
        let sets = vec![
            set("aux", "embed & rerank"),
            set("g_gemma", "(gemma-q4 | gemma-q4-nothink)"),
            set("pack1", "+g_gemma & coder-30b & +aux"),
        ];
        assert_eq!(
            set_member_ids(&sets, &sets[2]),
            vec![
                "gemma-q4".to_string(),
                "coder-30b".to_string(),
                "embed".to_string(),
                "rerank".to_string()
            ]
        );
        // A set that names an alternative group directly, not through a helper.
        assert_eq!(set_member_ids(&sets, &sets[1]), vec!["gemma-q4".to_string()]);
        assert_eq!(
            set_member_ids(&sets, &sets[0]),
            vec!["embed".to_string(), "rerank".to_string()]
        );
    }

    /// Pack order carries no meaning to llama-swap, so the only thing it has to be is
    /// stable. A re-measure that moves a footprint by hundredths of a GB must not
    /// rename packs, because `drift` then reports an out-of-sync matrix that is in
    /// fact identical.
    #[test]
    fn pack_order_survives_a_hundredth_of_a_gb() {
        let roster = |wobble: f64| {
            vec![
                footprint("a", ModelType::Llm, Some("/a.gguf"), 30.0),
                footprint("b", ModelType::Llm, Some("/b.gguf"), 30.0 + wobble),
                footprint("c", ModelType::Llm, Some("/c.gguf"), 30.0),
                footprint("d", ModelType::Llm, Some("/d.gguf"), 30.0),
            ]
        };
        let named = |models: &[ModelFootprint]| {
            let plan = build(&BuildInput {
                models,
                policy: &budgeted(OnUnconfirmed::Warn),
                baseline: 0.16,
                budget: 111.5,
                host: None,
            })
            .unwrap();
            plan.sets
                .iter()
                .filter(|set| set.name.starts_with("pack"))
                .map(|set| (set.name.clone(), set.expr.clone()))
                .collect::<Vec<_>>()
        };

        let steady = named(&roster(0.0));
        assert!(steady.len() > 1, "the roster has to produce several packs to order");
        // The same roster re-measured, one model 0.01 GB heavier: the packs are the
        // same packs and must keep the same names.
        assert_eq!(steady, named(&roster(0.01)));
        assert_eq!(steady, named(&roster(-0.01)));
    }

    /// A `-cram` suggestion is only offered where it would actually work. Rounded
    /// DOWN to a multiple of 256 MiB, so the round number is never larger than what
    /// fits.
    #[test]
    fn a_cram_suggestion_is_a_settable_value_or_it_is_not_offered() {
        assert_eq!(cram_mib(5.9), 5888);
        assert_eq!(cram_mib(4.0), 4096);
        // Never rounds up past the allowance.
        assert!((cram_mib(2.999) as f64) <= 2.999 * 1024.0);

        // Nothing to divide: a roster of image servers holds no prompt cache, so an
        // overrun is in measured memory and no `-cram` touches it.
        let image = |id: &str, file: &str| ModelFootprint {
            host_gb: Some(20.0),
            cache_gb: 0.0,
            holds_cache: false,
            cache_flag: "-cram",
            occupies_slot: true,
            id: id.to_string(),
            model_type: ModelType::Image,
            primary_file: Some(file.to_string()),
            d_total: 5.0,
        };
        let plan = build(&BuildInput {
            models: &[image("i1", "/i1.gguf"), image("i2", "/i2.gguf")],
            policy: &budgeted(OnUnconfirmed::Warn),
            baseline: 0.16,
            budget: 111.5,
            host: Some(HostBudget { baseline: 4.0, total: 31.7 }),
        })
        .unwrap();
        assert!(!plan.host_over.is_empty(), "the image pool is over the host ceiling");
        assert_eq!(plan.host_cram_gb, None);
        assert!(plan
            .warnings
            .iter()
            .any(|warning| warning.contains("No `-cram` value fixes this")));
    }

    /// With no host budget the plan is GPU-only and says so by leaving the host
    /// fields empty, rather than reporting a ceiling nothing was checked against.
    #[test]
    fn without_a_host_budget_nothing_is_host_checked() {
        let plan = build(&BuildInput {
            models: &scenario(),
            policy: &budgeted(OnUnconfirmed::Warn),
            baseline: 0.16,
            budget: 111.5,
            host: None,
        })
        .unwrap();
        assert_eq!(plan.host_ceiling, None);
        assert!(plan.host_over.is_empty());
        assert!(plan.sets.iter().all(|set| set.host_footprint.is_none()));
    }

    #[test]
    fn fit_invariant_holds_for_every_set() {
        let models = scenario();
        let policy = Policy::default(); // margin 4.0, flat
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();
        // ceiling = 96; every emitted set must fit (Principle #1).
        for set in &plan.sets {
            assert!(
                set.footprint <= plan.ceiling + 1e-6,
                "set {} = {:.2} > ceiling {:.2}",
                set.name,
                set.footprint,
                plan.ceiling
            );
            assert!(set.fanout <= 1000);
        }
        assert!((plan.ceiling - 96.0).abs() < 1e-9);
    }

    #[test]
    fn twins_collapse_and_huge_is_heavy() {
        let models = scenario();
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();

        // "huge" is a heavy → appears only in a heavy_ set, never in a pack.
        assert_eq!(plan.n_heavies, 1);
        let heavy = plan.sets.iter().find(|set| set.name.starts_with("heavy_")).unwrap();
        assert!(heavy.expr.contains("huge"));
        for set in plan.sets.iter().filter(|set| set.name.starts_with("pack")) {
            assert!(!set.expr.contains("huge"), "pack must not contain a heavy");
        }

        // twin + twin-nothink collapse into one `(a | b)` helper.
        let helper = plan.sets.iter().find(|set| set.name.starts_with("g_twin")).unwrap();
        assert!(
            helper.expr.contains("twin")
                && helper.expr.contains("twin-nothink")
                && helper.expr.contains('|')
        );

        // aux rides along (embed+rerank = 14).
        assert!((plan.aux_cost - 14.0).abs() < 1e-9);
    }

    #[test]
    fn a_declared_group_collapses_into_one_unit() {
        // Two DISTINCT gemma models (different files) that `flat` would keep
        // separate. Under `family` with a [groups] declaration they collapse into
        // one mutually-exclusive unit, sized by the larger (23).
        let models = vec![
            footprint("embed", ModelType::Embed, Some("/e.gguf"), 5.0),
            footprint("gemma-q4", ModelType::Llm, Some("/g4.gguf"), 20.0),
            footprint("gemma-abliterated", ModelType::Llm, Some("/gab.gguf"), 23.0),
            footprint("other", ModelType::Llm, Some("/o.gguf"), 25.0),
        ];
        let mut policy = Policy {
            ..Policy::default()
        };
        policy.groups.insert(
            "gemma".to_string(),
            vec!["gemma-q4".to_string(), "gemma-abliterated".to_string()],
        );

        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();

        // one helper for the collapsed group: (gemma-q4 | gemma-abliterated)
        let helper = plan.sets.iter().find(|set| set.name == "g_gemma").expect("g_gemma helper");
        assert!(
            helper.expr.contains("gemma-q4")
                && helper.expr.contains("gemma-abliterated")
                && helper.expr.contains('|')
        );

        // Both variants appear together only in the `g_gemma` helper, as `|`
        // alternatives (exactly one loads). No OTHER set may name both - they must
        // be referenced via `+g_gemma`, never co-resident.
        for set in plan.sets.iter().filter(|set| set.name != "g_gemma") {
            assert!(
                !(set.expr.contains("gemma-q4") && set.expr.contains("gemma-abliterated")),
                "set {} co-locates both gemma variants: {}",
                set.name,
                set.expr
            );
        }

        // the group pairs with `other` via its +g_gemma reference
        assert!(
            plan.sets
                .iter()
                .any(|set| set.name.starts_with("pack") && set.expr.contains("+g_gemma") && set.expr.contains("other")),
            "expected a pack pairing the gemma group with `other`"
        );
    }

    /// llama-swap solves set expressions symbolically and sets no limit on how many
    /// combinations one expands to, so a set is never dropped for its fan-out. Two
    /// groups of 32 variants pair in one pack of 32 x 32 = 1024 combinations.
    #[test]
    fn a_set_is_kept_whatever_its_fan_out() {
        let mut models = Vec::new();
        for group in ["gA", "gB"] {
            for index in 0..32 {
                models.push(footprint(
                    &format!("{group}-{index}"),
                    ModelType::Llm,
                    Some(&format!("/{group}-{index}.gguf")),
                    1.0,
                ));
            }
        }
        let mut policy = Policy::default();
        policy.groups.insert("gA".to_string(), (0..32).map(|index| format!("gA-{index}")).collect());
        policy.groups.insert("gB".to_string(), (0..32).map(|index| format!("gB-{index}")).collect());
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &policy,
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();
        assert!(plan.sets.iter().any(|set| set.fanout == 1024), "{:?}", plan.sets);
        assert!(plan.warnings.iter().all(|warning| !warning.contains("1000")));
    }

    #[test]
    fn a_fitting_pair_is_declared_and_a_too_big_one_is_not() {
        let models = scenario();
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();
        // small-a(20)+small-b(25)+base(0.16)+aux(14) = 59.16 ≤ 96 → some pack covers both.
        let covers_pair = plan.sets.iter().any(|set| {
            set.name.starts_with("pack") && set.expr.contains("small-a") && set.expr.contains("small-b")
        });
        assert!(covers_pair, "expected a pack co-locating small-a + small-b");
    }

    #[test]
    fn no_aux_models_means_no_dangling_aux_reference() {
        // A roster with no embed/rerank/stt/tts must never emit a `+aux` reference
        // (there's no `aux` set to point at) - that would be an invalid block.
        let models = vec![
            footprint("model-a", ModelType::Llm, Some("/a.gguf"), 20.0),
            footprint("model-b", ModelType::Llm, Some("/b.gguf"), 25.0),
        ];
        // roomy budget: both are light, packs get emitted
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();
        assert!(!plan.sets.iter().any(|set| set.name == "aux"));
        for set in &plan.sets {
            assert!(!set.expr.contains("+aux"), "dangling +aux in {}: {}", set.name, set.expr);
        }
        // tight budget: both become heavies (also must not reference +aux)
        let tight = build(&BuildInput {
            host: None,
            models: &models,
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 30.0,
        })
        .unwrap();
        for set in &tight.sets {
            assert!(!set.expr.contains("+aux"), "dangling +aux in {}: {}", set.name, set.expr);
        }
    }

    #[test]
    fn whole_light_roster_that_fits_is_one_maximal_pack() {
        // Many small models that ALL co-reside: the single maximal pack is all of
        // them. This is the roster the old enumerate-all-then-filter pass hung on
        // (2^n subsets + O(subsets²) filter); it must now resolve to exactly one
        // pack, instantly, via the short-circuit.
        let mut models = Vec::new();
        for index in 0..20 {
            models.push(footprint(
                &format!("m{index}"),
                ModelType::Llm,
                Some(&format!("/m{index}.gguf")),
                4.0, // 20 × 4 = 80 GB, all fit under a 96 GB ceiling
            ));
        }
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();
        let packs: Vec<_> = plan.sets.iter().filter(|set| set.name.starts_with("pack")).collect();
        assert_eq!(packs.len(), 1, "the all-fit roster must yield exactly one maximal pack");
        for index in 0..20 {
            assert!(packs[0].expr.contains(&format!("m{index}")), "pack must contain every unit");
        }
        assert!(plan.warnings.is_empty(), "an all-fit roster is not an overflow");
        for set in &plan.sets {
            assert!(set.footprint <= plan.ceiling + 1e-6);
        }
    }

    #[test]
    fn enumeration_overflow_truncates_and_warns_under_group() {
        // Many DISTINCT units that pairwise fit but can't all co-reside → the
        // maximal-pack count explodes (≈ C(n,k)). Under `group` (default) the build
        // must still terminate: keep a bounded, valid set of packs and warn.
        let mut models = Vec::new();
        for index in 0..40 {
            models.push(footprint(
                &format!("m{index}"),
                ModelType::Llm,
                Some(&format!("/m{index}.gguf")),
                8.0, // 40 × 8 = 320 GB ≫ ceiling, but any ~11 co-reside → huge C(40,11)
            ));
        }
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();
        let packs = plan.sets.iter().filter(|set| set.name.starts_with("pack")).count();
        assert!(packs <= MAX_PACKS, "packs must be bounded by MAX_PACKS");
        assert!(
            plan.warnings.iter().any(|warning| warning.contains("too many co-residency combinations")),
            "expected an enumeration-overflow warning"
        );
        // every emitted pack still fits - truncation never emits an unsafe set
        for set in &plan.sets {
            assert!(set.footprint <= plan.ceiling + 1e-6, "{} exceeds ceiling", set.name);
        }
    }

    #[test]
    fn enumeration_overflow_refuses_under_error() {
        use crate::policy::OnOverflow;
        let mut models = Vec::new();
        for index in 0..40 {
            models.push(footprint(
                &format!("m{index}"),
                ModelType::Llm,
                Some(&format!("/m{index}.gguf")),
                8.0,
            ));
        }
        let policy = Policy {
            on_overflow: OnOverflow::Error,
            ..Policy::default()
        };
        assert!(
            build(&BuildInput {
            host: None,
                models: &models,
                policy: &policy,
                baseline: 0.16,
                budget: 100.0,
            })
            .is_err(),
            "an enumeration overflow under `error` must refuse the build"
        );
    }

    /// The cost of a model in a built plan, or `None` if none was emitted for it.
    fn cost_of(plan: &MatrixPlan, id: &str) -> Option<u32> {
        plan.evict_costs
            .iter()
            .find(|(model, _)| model == id)
            .map(|(_, cost)| *cost)
    }

    /// Every model that can run carries a cost, ranked image < aux < llm, so the
    /// solver never has to compare body counts. A heavy is an llm: it sits in exactly
    /// one declared set, so a tier of its own would only change the answer when an
    /// image is requested beside it, and there the llm tier is already the right one.
    #[test]
    fn every_runnable_model_gets_a_type_ranked_cost() {
        let plan = build(&BuildInput {
            host: None,
            models: &scenario(),
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();

        use crate::policy::{EMBED_EVICT_COST, IMAGE_EVICT_COST, RERANK_EVICT_COST};

        // Tiers follow the model's TYPE, ordered by what it costs to get it back.
        for image in ["img-a", "img-b"] {
            assert_eq!(cost_of(&plan, image), Some(IMAGE_EVICT_COST), "{image}");
        }
        assert_eq!(cost_of(&plan, "embed"), Some(EMBED_EVICT_COST));
        assert_eq!(cost_of(&plan, "rerank"), Some(RERANK_EVICT_COST));

        // …including both halves of a collapsed twin, and the heavy. The llm tier is
        // derived, so assert the guarantee rather than the number: keeping one LLM
        // must beat keeping the whole idle image pool.
        let image_pool: u32 = ["img-a", "img-b"]
            .iter()
            .filter_map(|id| cost_of(&plan, id))
            .sum();
        for llm in ["small-a", "small-b", "mid", "twin", "twin-nothink", "huge"] {
            let cost = cost_of(&plan, llm).unwrap_or_else(|| panic!("no cost for {llm}"));
            assert!(cost > image_pool, "{llm} at {cost} does not outweigh the pool at {image_pool}");
            assert!(cost > RERANK_EVICT_COST, "{llm} at {cost} is not above the service tiers");
        }
        assert_eq!(plan.evict_costs.len(), scenario().len(), "every model, exactly once");
    }

    /// The reported failure: an idle image pool outvoting the model in use. With
    /// uniform costs, keeping four images (4) beat keeping one LLM (1), so the solver
    /// evicted the LLM and the pair thrashed. Keeping either LLM must now cost strictly
    /// more than keeping the whole pool.
    #[test]
    fn one_llm_outweighs_the_whole_idle_image_pool() {
        let mut models = vec![
            footprint("chat-a", ModelType::Llm, Some("/a.gguf"), 28.0),
            footprint("chat-b", ModelType::Llm, Some("/b.gguf"), 26.0),
            footprint("embed", ModelType::Embed, Some("/e.gguf"), 4.0),
        ];
        for index in 0..4 {
            models.push(footprint(
                &format!("img-{index}"),
                ModelType::Image,
                Some(&format!("/i{index}.gguf")),
                8.0,
            ));
        }
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 111.5,
        })
        .unwrap();

        let pool: u32 = (0..4).map(|index| cost_of(&plan, &format!("img-{index}")).unwrap()).sum();
        for llm in ["chat-a", "chat-b"] {
            assert!(
                cost_of(&plan, llm).unwrap() > pool,
                "keeping {llm} ({:?}) must beat keeping the {pool}-cost image pool",
                cost_of(&plan, llm)
            );
        }
        // …and it scales with the pool rather than resting on a magic number: a
        // dearer image tier lifts the llm tier with it.
        let dear_images = Policy {
            evict_costs: crate::policy::EvictCosts {
                image: Some(6),
                ..Default::default()
            },
            ..Policy::default()
        };
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &dear_images,
            baseline: 0.16,
            budget: 111.5,
        })
        .unwrap();
        assert_eq!(cost_of(&plan, "img-0"), Some(6));
        assert_eq!(cost_of(&plan, "chat-a"), Some(25), "4 x 6 + 1");
    }

    /// Per-id override beats the role tier; an override naming nothing in the matrix
    /// is a typo the operator has to be told about, not a silent no-op.
    #[test]
    fn a_per_id_override_wins_and_an_unknown_id_warns() {
        let mut costs = crate::policy::EvictCosts {
            aux: Some(2),
            ..Default::default()
        };
        costs.models.insert("small-a".to_string(), 99);
        costs.models.insert("smal-a".to_string(), 99);
        let policy = Policy {
            evict_costs: costs,
            ..Policy::default()
        };

        let plan = build(&BuildInput {
            host: None,
            models: &scenario(),
            policy: &policy,
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();

        assert_eq!(cost_of(&plan, "small-a"), Some(99), "the override wins");
        assert_eq!(
            cost_of(&plan, "small-b"),
            Some(crate::policy::MIN_LLM_EVICT_COST),
            "its neighbour keeps the tier"
        );
        assert_eq!(cost_of(&plan, "embed"), Some(2), "the `aux` shorthand prices the services");
        assert!(cost_of(&plan, "smal-a").is_none(), "an unknown id emits nothing");
        assert!(
            plan.warnings.iter().any(|warning| warning.contains("smal-a")),
            "expected a typo warning, got {:?}",
            plan.warnings
        );
    }

    #[test]
    fn a_model_too_big_to_run_gets_no_cost() {
        let models = vec![
            footprint("chat", ModelType::Llm, Some("/c.gguf"), 20.0),
            footprint("giant", ModelType::Llm, Some("/g.gguf"), 200.0),
        ];
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();

        assert!(plan.excluded.contains(&"giant".to_string()));
        assert!(cost_of(&plan, "giant").is_none(), "nothing can evict what cannot load");
        assert_eq!(cost_of(&plan, "chat"), Some(crate::policy::MIN_LLM_EVICT_COST));
    }

    #[test]
    fn heavy_that_fits_with_aux_keeps_aux() {
        // ceiling 92. heavy(75): base+75+small(15)+aux(5) = 95.16 > 92 → heavy,
        // but base+75+aux(5) = 80.16 ≤ 92 → it keeps `+aux`.
        let models = vec![
            footprint("embed", ModelType::Embed, Some("/e.gguf"), 5.0),
            footprint("small", ModelType::Llm, Some("/s.gguf"), 15.0),
            footprint("heavy", ModelType::Llm, Some("/h.gguf"), 75.0),
        ];
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 96.0,
        })
        .unwrap();
        let heavy = plan.sets.iter().find(|set| set.name == "heavy_heavy").unwrap();
        assert!(heavy.expr.contains("+aux"), "a heavy that fits with aux must keep it");
        assert!(heavy.footprint <= plan.ceiling + 1e-6);
        assert!(plan.excluded.is_empty());
    }
}
