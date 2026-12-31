//! The plan for whichever llama-swap router the policy names, behind one type, so
//! `build`, `apply` and `drift` never branch on the router themselves.

use anyhow::Result;
use indexmap::IndexMap;

use crate::build::{self, MatrixPlan};
use crate::cache::Store;
use crate::capacity::{self, CapacityPlan};
use crate::policy::{Policy, Router};

/// Said once per plan under `router = "matrix"`.
pub const MATRIX_DEPRECATED: &str = "`router = \"matrix\"` is deprecated: llama-swap's capacity \
     router plans the same box from pools, without declaring every combination. It keeps \
     working; set `router = \"capacity\"` (the default) to switch";

pub enum Planned {
    Capacity(CapacityPlan),
    Matrix(MatrixPlan),
}

impl Planned {
    /// Resolve the config and store, and plan for `policy.router`.
    pub fn resolve(
        config_path: &str,
        policy: &Policy,
        budget_override: Option<f64>,
        store: &Store,
    ) -> Result<Planned> {
        let resolved = build::resolve_footprints(config_path, policy, budget_override, store)?;
        Ok(match policy.router {
            Router::Capacity => {
                let ids: Vec<String> = crate::config::parse_file(config_path, policy)?
                    .models
                    .into_iter()
                    .map(|record| record.id)
                    .collect();
                Planned::Capacity(capacity::plan_capacity(resolved, policy, &ids)?)
            }
            Router::Matrix => {
                let mut plan = build::plan_matrix(resolved, policy)?;
                plan.warnings.insert(0, MATRIX_DEPRECATED.to_string());
                Planned::Matrix(plan)
            }
        })
    }

    pub fn router(&self) -> &'static str {
        match self {
            Planned::Capacity(_) => "capacity",
            Planned::Matrix(_) => "matrix",
        }
    }

    pub fn warnings(&self) -> &[String] {
        match self {
            Planned::Capacity(plan) => &plan.warnings,
            Planned::Matrix(plan) => &plan.warnings,
        }
    }

    pub fn unconfirmed(&self) -> &[String] {
        match self {
            Planned::Capacity(plan) => &plan.unconfirmed,
            Planned::Matrix(plan) => &plan.unconfirmed,
        }
    }

    /// Models planned without a usable measurement: excluded from the matrix, or
    /// charged every pool in full by the capacity plan.
    pub fn excluded(&self) -> &[String] {
        match self {
            Planned::Capacity(plan) => &plan.alone,
            Planned::Matrix(plan) => &plan.excluded,
        }
    }

    /// Models with a smaller footprint already measured on this box under other flags.
    pub fn cheaper(&self) -> &[crate::build::Cheaper] {
        match self {
            Planned::Capacity(plan) => &plan.cheaper,
            Planned::Matrix(plan) => &plan.cheaper,
        }
    }

    /// Footprints the operator declared rather than measured.
    pub fn hand_set(&self) -> &[String] {
        match self {
            Planned::Capacity(plan) => &plan.hand_set,
            Planned::Matrix(plan) => &plan.hand_set,
        }
    }

    /// True when no footprint sum was ever checked against the device.
    pub fn unvalidated(&self) -> bool {
        match self {
            Planned::Capacity(plan) => plan.unvalidated,
            Planned::Matrix(plan) => plan.unvalidated,
        }
    }

    /// Why host RAM was not planned, when it was not.
    pub fn host_skipped(&self) -> Option<&str> {
        match self {
            Planned::Capacity(plan) => plan.host_skipped.as_deref(),
            Planned::Matrix(plan) => plan.host_skipped.as_deref(),
        }
    }

    /// How many model stanzas carry generated keys (capacity), or sets are declared
    /// (matrix).
    pub fn written_count(&self) -> (usize, usize) {
        match self {
            Planned::Capacity(plan) => (plan.models.len(), 0),
            Planned::Matrix(plan) => (0, plan.sets.len()),
        }
    }

    /// The `router:` subtree to write under `routing:`.
    pub fn router_text(&self) -> String {
        match self {
            Planned::Capacity(plan) => capacity::render_router(plan),
            Planned::Matrix(plan) => crate::matrix::render_router(plan),
        }
    }

    /// The generated keys per model stanza. Empty under the matrix router, which
    /// carries nothing per model, so a move back to it removes the capacity keys.
    pub fn model_lines(&self) -> IndexMap<String, Vec<String>> {
        match self {
            Planned::Capacity(plan) => plan
                .models
                .iter()
                .map(|(id, model)| (id.clone(), capacity::model_lines(model)))
                .collect(),
            Planned::Matrix(_) => IndexMap::new(),
        }
    }

    /// Everything `apply` would write, as one YAML document.
    pub fn preview(&self) -> String {
        match self {
            Planned::Capacity(plan) => capacity::render_preview(plan),
            Planned::Matrix(plan) => crate::matrix::render(plan),
        }
    }

    /// The oldest llama-swap release that reads this output.
    pub fn min_llama_swap(&self) -> u32 {
        match self {
            Planned::Capacity(_) => crate::apply::MIN_CAPACITY_VERSION,
            Planned::Matrix(_) => crate::apply::MIN_MATRIX_VERSION,
        }
    }

    /// One line on the size of the plan, for a human report.
    pub fn summary(&self) -> String {
        match self {
            Planned::Capacity(plan) => format!(
                "{} pools, {} models ({} aux, {} alone)",
                plan.pools.len(),
                plan.models.len(),
                plan.aux.len(),
                plan.alone.len()
            ),
            Planned::Matrix(plan) => {
                format!("{} sets ({} packs, {} heavies)", plan.sets.len(), plan.n_packs, plan.n_heavies)
            }
        }
    }
}
