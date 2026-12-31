//! llama-matrix-core - the library behind the `llama-matrix` CLI.
//!
//! `llama-matrix` measures each of a llama-swap server's models' real GPU memory
//! footprint, then plans llama-swap's routing from those numbers: capacity pools
//! and each model's usage of them (the default), or a co-residency matrix that
//! declares only the combinations that fit (deprecated). llama-swap cannot measure
//! memory, it trusts the numbers it is given, so the plan only ever overstates a
//! cost (under-declaring is safe; over-declaring OOMs).
//!
//! Every capability lives here as a typed function; the `llama-matrix` binary is a
//! thin `--json`-emitting CLI on top. See ../../ARCHITECTURE.md and PRINCIPLES.md.
//!
//! Design rules that hold across the crate:
//! - Measure reality; never guess a footprint (an unmeasurable model is excluded).
//! - Two phases, two side-effect profiles: `measure` touches the GPU; `build` is pure.
//! - The live config is written in exactly one place (`apply`).
//! - Fail loud, never silent (undetected budget, failed load, combo-cap overflow).

pub mod apply; // version gate -> backup -> structural write -> liveness check -> rollback
pub mod capacity; // the capacity router plan: pools and per-model usage from footprints
pub mod build; // variant-collapse, roles, the knapsack, heavy classification -> a plan
pub mod cache; // the per-model measurement store (measurements/<id>.json + _box.json)
pub mod drift; // drift: the live routing against a fresh build, entry by entry
pub mod config; // parse llama-swap config.yaml (+ macro expansion) into model records
pub mod matrix; // render a matrix plan as a `routing.router` subtree (deprecated router)
pub mod measure; // phase 1: trigger -> ready -> stabilize; lockfile; failure classes
pub mod model; // per-model record: id, cmd, type, primary_file, param_hash
pub mod param_hash; // the footprint key: a hash of only the memory-affecting flags
pub mod plan; // the plan for the configured router, behind one type
pub mod platform; // GpuMemory trait + AMD sysfs / NVIDIA backends
pub mod policy; // llama-matrix.toml: budget/margin/caps/roles/groups/types/paths
pub mod report; // typed --json report shapes (one source of truth per verb; D16)
pub mod settings; // the `configure` get/set/unset/list/keys surface (scalars)
pub mod ui; // stdout/stderr discipline + colour
pub mod weights; // what a command loads off disk: shard chains, the weights-on-disk floor
pub mod yaml_edit; // text-preserving, structure-aware edits of config.yaml, verified by a parse
