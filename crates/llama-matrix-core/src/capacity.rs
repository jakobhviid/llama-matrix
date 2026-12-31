//! Plan llama-swap's **capacity router** from measured footprints.
//!
//! The capacity router (llama-swap v267+) needs no list of combinations: it is given
//! pools with integer sizes, and each model's usage of each pool, and loads any
//! combination that fits every pool. What it does not do is measure, so the numbers
//! are this tool's: the same footprints, ceiling, host arithmetic, aux reservation
//! and eviction tiers the matrix plan uses, expressed as pools.
//!
//! | llama-matrix | capacity router |
//! |---|---|
//! | GPU ceiling | pool `gpu`: `budget - margin - baseline - aux`, in MiB |
//! | host ceiling | pool `ram`: `host_total - host_margin - host_baseline - aux - spill`, in MiB |
//! | GTT spill | `max(0, ceiling - vram_total)`: GPU memory a full `gpu` pool takes from host RAM |
//! | aux ride-along | aux uses nothing; its total is taken out of `gpu` and `ram` up front |
//! | `[groups]` entry | pool `group_<name>` of 1, each member using 1 |
//! | `max_models_per_set` | pool `models`, each non-aux model using 1 |
//! | `max_cache_holders_per_set` | pool `caches`, each non-aux cache holder using 1 |
//! | evict tiers, `[evict_costs.models]` | each model's `evict_cost` |
//!
//! Every usage is rounded **up** to whole MiB and every pool **down**, so rounding can
//! only make a plan more conservative.

use anyhow::Result;
use indexmap::IndexMap;

use crate::build::{is_aux, ModelFootprint, Resolved};
use crate::model::ModelType;
use crate::policy::{OnHostOverflow, OnUnconfirmed, Policy};

/// MiB per GB, in this tool's units (a GB is 2^30 bytes, as the GPU sensor reads).
const MIB_PER_GB: f64 = 1024.0;

/// What a model is charged, and why.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ModelCapacity {
    /// Usage per pool, in the pool's units. Every pool is named, zeros included, so
    /// the line says what the model costs rather than leaving it to defaults.
    pub capacities: IndexMap<String, i64>,
    pub evict_cost: u32,
    /// `aux`, `measured`, `hand-set`, or `alone` (a model that is charged every pool
    /// in full, so it only ever runs alone; see [`CapacityPlan::alone`]).
    pub basis: &'static str,
}

/// The capacity router's configuration for this box.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CapacityPlan {
    /// Pool name to size. `gpu` always; `ram` when the host side is planned; the
    /// others when their policy knob or `[groups]` entry exists.
    pub pools: IndexMap<String, i64>,
    /// Per model id, in config order.
    pub models: IndexMap<String, ModelCapacity>,
    /// Models reserved up front (aux): they use nothing at runtime.
    pub aux: Vec<String>,
    pub aux_gpu_gb: f64,
    pub aux_host_gb: f64,
    /// Host RAM a full `gpu` pool takes beyond dedicated VRAM, held out of `ram`.
    pub gtt_spill_gb: f64,
    /// Models charged every pool in full, so they run alone: unmeasured, excluded as
    /// unconfirmed, or larger than a pool. llama-swap still serves them; this is
    /// what keeps an unknown footprint from reading as free.
    pub alone: Vec<String>,
    pub warnings: Vec<String>,
    pub unconfirmed: Vec<String>,
    pub hand_set: Vec<String>,
    pub cheaper: Vec<crate::build::Cheaper>,
    pub unvalidated: bool,
    pub baseline: f64,
    pub budget: f64,
    pub margin: f64,
    pub ceiling: f64,
    /// The host ceiling the `ram` pool was sized from, when there is one.
    pub host_ceiling: Option<f64>,
    /// Why there is no `ram` pool, when there is none.
    pub host_skipped: Option<String>,
}

fn mib_up(gb: f64) -> i64 {
    (gb.max(0.0) * MIB_PER_GB).ceil() as i64
}

fn mib_down(gb: f64) -> i64 {
    (gb.max(0.0) * MIB_PER_GB).floor() as i64
}

/// The pool name for a `[groups]` entry.
pub fn group_pool(name: &str) -> String {
    let key: String = name
        .chars()
        .map(|character| if character.is_ascii_alphanumeric() { character } else { '_' })
        .collect();
    format!("group_{key}")
}

/// Plan the capacity router from resolved footprints. `ids` is every model id in the
/// config, in config order, so a model with no measurement is still charged.
pub fn plan_capacity(resolved: Resolved, policy: &Policy, ids: &[String]) -> Result<CapacityPlan> {
    let Resolved {
        footprints,
        budget,
        baseline,
        vram_total,
        host,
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
    let mut warnings = store_warnings;
    warnings.extend(suspect);

    let ceiling = budget - policy.margin;
    let by_id: IndexMap<&str, &ModelFootprint> =
        footprints.iter().map(|model| (model.id.as_str(), model)).collect();
    let aux: Vec<&ModelFootprint> =
        footprints.iter().filter(|model| is_aux(model, policy)).collect();
    let aux_gpu: f64 = aux.iter().map(|model| model.d_total).sum();
    let aux_host: f64 = aux.iter().map(|model| model.host_gb.unwrap_or(0.0)).sum();

    // A device whose pool spans GTT serves whatever does not fit its dedicated VRAM
    // from host RAM. Each model's host reading was taken alone, below the VRAM line,
    // so none of it contains that overflow: a combination that fills the `gpu` pool
    // takes up to this much host RAM that no model is charged for, and the `ram` pool
    // gives it up front.
    let gtt_spill_gb = vram_total.map_or(0.0, |vram| (ceiling - vram).max(0.0));

    // ---- pools ----
    let mut pools: IndexMap<String, i64> = IndexMap::new();
    pools.insert("gpu".to_string(), mib_down(ceiling - baseline - aux_gpu));

    // The host side becomes a pool only when it can be planned and the policy asks
    // for it to bind. `warn` reports rather than decides on the matrix side, because
    // one term of the host sum is a declared cap rather than a measurement; a pool
    // that is not enforced is that same choice here.
    let (host_ceiling, host_skipped) = match (&host, policy.on_host_overflow) {
        (Ok(host), OnHostOverflow::Exclude | OnHostOverflow::Error) => {
            let host_ceiling = host.total - policy.host_margin;
            let ram = mib_down(host_ceiling - host.baseline - aux_host - gtt_spill_gb);
            if ram <= 0 {
                anyhow::bail!(
                    "the host RAM pool is empty: {:.1} GB of host RAM less the {:.1} GB host \
                     margin, the {:.1} GB host baseline, {aux_host:.1} GB of aux and the \
                     {gtt_spill_gb:.1} GB a full GPU pool takes from host RAM beyond its \
                     dedicated VRAM leaves nothing. Lower `budget`, or set `on_host_overflow` \
                     to \"warn\"",
                    host.total,
                    policy.host_margin,
                    host.baseline
                );
            }
            pools.insert("ram".to_string(), ram);
            (Some(host_ceiling), None)
        }
        (Ok(_), OnHostOverflow::Warn) => (
            None,
            Some(
                "`on_host_overflow = \"warn\"`, so host RAM is not a pool: set it to \"exclude\" \
                 to have the router keep host RAM within its ceiling"
                    .to_string(),
            ),
        ),
        (Err(reason), _) => (None, Some(reason.clone())),
    };
    if let Some(cap) = policy.max_models_per_set {
        pools.insert("models".to_string(), cap as i64);
    }
    if let Some(cap) = policy.max_cache_holders_per_set {
        pools.insert("caches".to_string(), cap as i64);
    }
    let mut group_of: IndexMap<&str, String> = IndexMap::new();
    for (name, members) in &policy.groups {
        let present: Vec<&String> = members
            .iter()
            .filter(|id| by_id.get(id.as_str()).is_some_and(|model| !is_aux(model, policy)))
            .collect();
        if present.is_empty() {
            continue;
        }
        let pool = group_pool(name);
        pools.insert(pool.clone(), 1);
        for id in present {
            group_of.insert(id.as_str(), pool.clone());
        }
    }
    if pools["gpu"] <= 0 {
        anyhow::bail!(
            "the GPU pool is empty: a {budget:.1} GB budget less the {:.1} GB margin, the \
             {baseline:.2} GB baseline and {aux_gpu:.1} GB of aux leaves nothing to plan with",
            policy.margin
        );
    }

    // ---- per-model usage ----
    let image_pool: u64 = footprints
        .iter()
        .filter(|model| model.model_type == ModelType::Image)
        .map(|model| policy.evict_costs.of(&model.id, model.model_type, 0) as u64)
        .sum();
    let excluded_unconfirmed = policy.on_unconfirmed == OnUnconfirmed::Exclude;
    let mut models: IndexMap<String, ModelCapacity> = IndexMap::new();
    let mut alone: Vec<String> = Vec::new();
    let mut too_large: Vec<String> = Vec::new();
    for id in ids {
        let footprint = by_id.get(id.as_str()).copied();
        let model_type = footprint.map_or(ModelType::Llm, |model| model.model_type);
        let evict_cost = policy.evict_costs.of(id, model_type, image_pool);
        let full = || pools.clone();
        let Some(model) = footprint else {
            // No usable measurement, or excluded as unconfirmed: an unknown footprint
            // must never read as zero, which is what an absent `capacities` means.
            alone.push(id.clone());
            models.insert(id.clone(), ModelCapacity { capacities: full(), evict_cost, basis: "alone" });
            continue;
        };
        if is_aux(model, policy) {
            let zeros = pools.keys().map(|pool| (pool.clone(), 0)).collect();
            models.insert(id.clone(), ModelCapacity { capacities: zeros, evict_cost, basis: "aux" });
            continue;
        }
        let mut capacities: IndexMap<String, i64> = IndexMap::new();
        for pool in pools.keys() {
            let usage = match pool.as_str() {
                "gpu" => mib_up(model.d_total),
                "ram" => mib_up(model.host_gb.unwrap_or(0.0)),
                "models" => i64::from(model.occupies_slot),
                "caches" => i64::from(model.holds_cache),
                group => i64::from(group_of.get(id.as_str()).is_some_and(|own| own == group)),
            };
            capacities.insert(pool.clone(), usage);
        }
        let over: Vec<&String> =
            capacities.iter().filter(|(pool, usage)| **usage > pools[*pool]).map(|(pool, _)| pool).collect();
        if !over.is_empty() {
            too_large.push(format!(
                "`{id}` ({:.1} GB) does not fit the {} pool{}",
                model.d_total,
                over.iter().map(|pool| format!("`{pool}`")).collect::<Vec<_>>().join(", "),
                if over.len() > 1 { "s" } else { "" }
            ));
            alone.push(id.clone());
            models.insert(id.clone(), ModelCapacity { capacities: full(), evict_cost, basis: "alone" });
            continue;
        }
        let basis = if hand_set.contains(id) { "hand-set" } else { "measured" };
        models.insert(id.clone(), ModelCapacity { capacities, evict_cost, basis });
    }

    // ---- warnings ----
    if !too_large.is_empty() {
        warnings.push(format!(
            "{}: each is charged every pool in full, so it only ever runs alone, and even alone \
             its measured footprint exceeds the pool, so loading it may run out of memory",
            too_large.join("; ")
        ));
    }
    let no_measurement: Vec<&String> =
        unmeasured.iter().filter(|id| models.contains_key(id.as_str())).collect();
    if !no_measurement.is_empty() {
        warnings.push(format!(
            "{} model(s) have no measurement and are charged every pool in full, so they run \
             alone: {}. Run `llama-matrix measure` to plan them",
            no_measurement.len(),
            no_measurement.iter().map(|id| id.as_str()).collect::<Vec<_>>().join(", ")
        ));
    }
    if excluded_unconfirmed && !dropped_unconfirmed.is_empty() {
        warnings.push(format!(
            "{} footprint(s) were recorded without confirming the model finished allocating, and \
             `on_unconfirmed = \"exclude\"` charges them every pool in full, so they run alone: \
             {}. Re-run `llama-matrix measure` to confirm them",
            dropped_unconfirmed.len(),
            dropped_unconfirmed.join(", ")
        ));
    } else if !unconfirmed.is_empty() {
        warnings.push(format!(
            "{} footprint(s) recorded without confirming the model finished allocating, so \
             possibly under-measured, and planned as measured: {}. Re-run `llama-matrix measure` \
             to confirm them, or set `on_unconfirmed` to \"exclude\" to run them alone",
            unconfirmed.len(),
            unconfirmed.join(", ")
        ));
    }
    let unknown: Vec<&str> = policy
        .evict_costs
        .models
        .keys()
        .map(String::as_str)
        .filter(|id| !models.contains_key(*id))
        .collect();
    if !unknown.is_empty() {
        warnings.push(format!(
            "`[evict_costs.models]` names {} model id(s) the config does not have: {}. Check \
             the spelling against the ids under `models:`",
            unknown.len(),
            unknown.join(", ")
        ));
    }
    if !contended.is_empty() {
        warnings.push(format!(
            "{} footprint(s) were measured while something else was resident, so they are \
             probably too high: {}. Quiesce the box and re-measure with `llama-matrix measure \
             --force`",
            contended.len(),
            contended.join(", ")
        ));
    }
    if let Some(pinned) = policy.evict_costs.llm {
        if u64::from(pinned) <= image_pool && image_pool > 0 {
            warnings.push(format!(
                "`[evict_costs] llm = {pinned}` does not outweigh the image models, whose costs sum \
                 to {image_pool}: the router minimises the summed cost of what it evicts, so it \
                 will drop a conversational model rather than every idle image server. Raise it \
                 above {image_pool}, or unset `llm` to let it derive"
            ));
        }
    }
    Ok(CapacityPlan {
        pools,
        models,
        aux: aux.iter().map(|model| model.id.clone()).collect(),
        aux_gpu_gb: aux_gpu,
        aux_host_gb: aux_host,
        gtt_spill_gb,
        alone,
        warnings,
        unconfirmed: if excluded_unconfirmed { dropped_unconfirmed } else { unconfirmed },
        hand_set,
        cheaper,
        unvalidated,
        baseline,
        budget,
        margin: policy.margin,
        ceiling,
        host_ceiling,
        host_skipped,
    })
}

/// The generated stanza lines for one model: `capacities` in flow style, then
/// `evict_cost`.
pub fn model_lines(model: &ModelCapacity) -> Vec<String> {
    let usage = model
        .capacities
        .iter()
        .map(|(pool, amount)| format!("{pool}: {amount}"))
        .collect::<Vec<_>>()
        .join(", ");
    vec![format!("capacities: {{{usage}}}"), format!("evict_cost: {}", model.evict_cost)]
}

/// The `router:` subtree for the capacity router, with the plan's figures and
/// warnings as comments.
pub fn render_router(plan: &CapacityPlan) -> String {
    let mut lines = vec!["router:".to_string()];
    lines.push(format!(
        "  # budget {:.1} GB | baseline {:.2} | margin {:.1} | ceiling {:.1} | aux reserved {:.1} GB ({})",
        plan.budget,
        plan.baseline,
        plan.margin,
        plan.ceiling,
        plan.aux_gpu_gb,
        if plan.aux.is_empty() { "none".to_string() } else { plan.aux.join(", ") }
    ));
    if let Some(reason) = &plan.host_skipped {
        lines.push(format!("  # no ram pool: {reason}"));
    } else if plan.gtt_spill_gb > 0.0 && plan.pools.contains_key("ram") {
        lines.push(format!(
            "  # ram holds back {:.1} GB: what a full gpu pool takes from host RAM beyond dedicated VRAM",
            plan.gtt_spill_gb
        ));
    }
    for warning in &plan.warnings {
        lines.push(format!("  # WARNING: {warning}"));
    }
    lines.push("  use: capacity".to_string());
    lines.push("  settings:".to_string());
    lines.push("    capacity:".to_string());
    lines.push("      pools:".to_string());
    for (pool, size) in &plan.pools {
        let note = match pool.as_str() {
            "gpu" => "MiB of GPU memory, after margin, baseline and aux".to_string(),
            "ram" => "MiB of host RAM, after margin, baseline and aux".to_string(),
            "models" => "models resident at once, aux not counted".to_string(),
            "caches" => "prompt-cache holders resident at once, aux not counted".to_string(),
            _ => "one of this [groups] entry at a time".to_string(),
        };
        lines.push(format!("        {pool}: {size}   # {note}"));
    }
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

/// A preview of everything `apply` writes, as one YAML document: the routing block,
/// then each model's generated keys.
pub fn render_preview(plan: &CapacityPlan) -> String {
    let mut text = String::from("routing:\n");
    for line in render_router(plan).lines() {
        text.push_str(&format!("  {line}\n"));
    }
    text.push_str("models:   # generated keys only; apply writes them as each stanza's last keys\n");
    for (id, model) in &plan.models {
        text.push_str(&format!("  {}:   # {}\n", quote_id(id), model.basis));
        for line in model_lines(model) {
            text.push_str(&format!("    {line}\n"));
        }
    }
    text
}

fn quote_id(id: &str) -> String {
    if id.chars().all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')) {
        id.to_string()
    } else {
        format!("{id:?}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::HostBudget;

    fn footprint(id: &str, model_type: ModelType, gb: f64, host: f64) -> ModelFootprint {
        ModelFootprint {
            id: id.to_string(),
            model_type,
            primary_file: Some(format!("/{id}.gguf")),
            d_total: gb,
            host_gb: Some(host),
            cache_gb: 0.0,
            holds_cache: model_type == ModelType::Llm,
            cache_flag: "-cram",
            occupies_slot: true,
        }
    }

    fn resolved(footprints: Vec<ModelFootprint>) -> Resolved {
        Resolved {
            footprints,
            budget: 111.5,
            baseline: 0.0,
            vram_total: None,
            host: Ok(HostBudget { baseline: 4.0, total: 64.0 }),
            unmeasured: Vec::new(),
            unconfirmed: Vec::new(),
            dropped_unconfirmed: Vec::new(),
            suspect: Vec::new(),
            contended: Vec::new(),
            cheaper: Vec::new(),
            hand_set: Vec::new(),
            store_warnings: Vec::new(),
            unvalidated: false,
        }
    }

    fn ids(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    /// The roster from issue #5, as pools: a group is a pool of one, not a slot sized by its
    /// largest member, so the house model and the default image model fit together.
    #[test]
    fn pools_carry_the_ceiling_aux_and_groups() {
        let mut policy = Policy { on_host_overflow: OnHostOverflow::Exclude, ..Policy::default() };
        policy.groups.insert("images".into(), vec!["klein".into(), "kontext".into()]);
        policy.max_models_per_set = Some(6);
        let plan = plan_capacity(
            resolved(vec![
                footprint("nano", ModelType::Llm, 86.0, 3.0),
                footprint("whisper", ModelType::Stt, 1.9, 0.5),
                footprint("klein", ModelType::Image, 8.77, 1.0),
                footprint("kontext", ModelType::Image, 21.15, 1.0),
            ]),
            &policy,
            &ids(&["nano", "whisper", "klein", "kontext", "unmeasured"]),
        )
        .unwrap();

        // 111.5 - 4 margin - 0 baseline - 1.9 aux = 105.6 GB.
        assert_eq!(plan.pools["gpu"], (105.6_f64 * 1024.0).floor() as i64);
        // 64 - 4 host margin - 4 host baseline - 0.5 aux.
        assert_eq!(plan.pools["ram"], (55.5_f64 * 1024.0).floor() as i64);
        assert_eq!(plan.pools["models"], 6);
        assert_eq!(plan.pools["group_images"], 1);

        let nano = &plan.models["nano"];
        assert_eq!(nano.capacities["gpu"], (86.0_f64 * 1024.0).ceil() as i64);
        assert_eq!(nano.capacities["group_images"], 0);
        assert_eq!(nano.capacities["models"], 1);
        let klein = &plan.models["klein"];
        assert_eq!(klein.capacities["group_images"], 1);
        assert!(
            nano.capacities["gpu"] + klein.capacities["gpu"] <= plan.pools["gpu"],
            "the house model and the default image model fit together"
        );
        // Aux uses nothing at runtime: it was reserved up front.
        assert!(plan.models["whisper"].capacities.values().all(|usage| *usage == 0));
        assert_eq!(plan.models["whisper"].basis, "aux");
        // An unmeasured model is never free.
        assert_eq!(plan.models["unmeasured"].capacities, plan.pools);
        assert_eq!(plan.alone, vec!["unmeasured".to_string()]);
        // The tiers carry over: an LLM outweighs every image.
        assert!(nano.evict_cost > klein.evict_cost);
    }

    #[test]
    fn a_model_larger_than_a_pool_runs_alone_and_is_named() {
        let plan = plan_capacity(
            resolved(vec![footprint("huge", ModelType::Llm, 120.0, 1.0)]),
            &Policy::default(),
            &ids(&["huge"]),
        )
        .unwrap();
        assert_eq!(plan.alone, vec!["huge".to_string()]);
        assert!(plan.warnings.iter().any(|warning| warning.contains("`huge`") && warning.contains("`gpu`")));
    }

    #[test]
    fn host_ram_is_a_pool_only_when_it_binds() {
        let plan = plan_capacity(
            resolved(vec![footprint("a", ModelType::Llm, 10.0, 1.0)]),
            &Policy::default(),
            &ids(&["a"]),
        )
        .unwrap();
        assert!(!plan.pools.contains_key("ram"), "warn reports rather than decides");
        assert!(plan.host_skipped.is_some());
    }

    /// On an APU the GPU pool spans dedicated VRAM and GTT, and GTT is host RAM. A
    /// combination over the VRAM line takes host RAM that no solo host reading holds,
    /// so the `ram` pool gives that much up front (seen on a 96 GB carve-out with
    /// 15.5 GB of GTT, where a full gpu pool spilled about 11 GB into host RAM).
    #[test]
    fn the_ram_pool_gives_up_what_the_gpu_pool_spills_past_vram() {
        let policy = Policy { on_host_overflow: OnHostOverflow::Exclude, ..Policy::default() };
        let footprints = vec![footprint("nano", ModelType::Llm, 10.0, 1.0)];
        let plain = plan_capacity(resolved(footprints.clone()), &policy, &ids(&["nano"])).unwrap();
        let mut apu = resolved(footprints);
        apu.vram_total = Some(96.0);
        let apu = plan_capacity(apu, &policy, &ids(&["nano"])).unwrap();
        // ceiling 111.5 - 4 = 107.5, so 11.5 GB of a full pool lands in host RAM.
        assert!((apu.gtt_spill_gb - 11.5).abs() < 1e-9);
        assert_eq!(plain.pools["ram"] - apu.pools["ram"], (11.5_f64 * 1024.0) as i64);
        assert!(render_router(&apu).contains("ram holds back 11.5 GB"));

        // A budget that never reaches past VRAM spills nothing.
        let mut small = resolved(vec![footprint("nano", ModelType::Llm, 10.0, 1.0)]);
        small.budget = 90.0;
        small.vram_total = Some(96.0);
        assert_eq!(plan_capacity(small, &policy, &ids(&["nano"])).unwrap().gtt_spill_gb, 0.0);
    }

    #[test]
    fn the_house_model_override_is_its_evict_cost() {
        let mut policy = Policy::default();
        policy.evict_costs.models.insert("nano".into(), 1000);
        let plan = plan_capacity(
            resolved(vec![footprint("nano", ModelType::Llm, 10.0, 1.0)]),
            &policy,
            &ids(&["nano"]),
        )
        .unwrap();
        assert_eq!(plan.models["nano"].evict_cost, 1000);
        assert!(plan.warnings.is_empty(), "{:?}", plan.warnings);
        assert_eq!(
            model_lines(&plan.models["nano"]),
            vec![format!("capacities: {{gpu: {}}}", 10 * 1024), "evict_cost: 1000".to_string()]
        );
    }

    /// A pin that names no model is a typo the operator cannot otherwise see: the
    /// house model keeps its type's default and gets evicted like any other.
    #[test]
    fn a_pin_naming_no_model_is_a_warning() {
        let mut policy = Policy::default();
        policy.evict_costs.models.insert("nanoo".into(), 1000);
        let plan = plan_capacity(
            resolved(vec![footprint("nano", ModelType::Llm, 10.0, 1.0)]),
            &policy,
            &ids(&["nano"]),
        )
        .unwrap();
        assert!(plan.warnings.iter().any(|w| w.contains("nanoo")), "{:?}", plan.warnings);
    }
}
