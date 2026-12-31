//! Render a [`MatrixPlan`](crate::build::MatrixPlan) for llama-swap's matrix router:
//! the `router:` subtree that goes under `routing:` (`use: matrix` and
//! `settings.matrix`), which `apply` writes through [`crate::yaml_edit`].

use crate::build::MatrixPlan;

/// The first line of the block older releases wrote as a top-level `matrix:` key,
/// which `apply` recognises and migrates.
pub const MARKER: &str = "# ==== GENERATED matrix block (llama-matrix) ====";

/// The `router:` subtree for the matrix router (ends with a newline).
pub fn render_router(plan: &MatrixPlan) -> String {
    let mut lines: Vec<String> = vec!["router:".to_string()];
    lines.push(format!(
        "  # budget {:.1} GB | baseline {:.2} | margin {:.1} | ceiling {:.1}",
        plan.budget, plan.baseline, plan.margin, plan.ceiling
    ));
    // Normalize a possible negative zero so an aux-less roster reads "0.0", not "-0.0".
    let aux_cost = if plan.aux_cost == 0.0 { 0.0 } else { plan.aux_cost };
    lines.push(format!(
        "  # {} packs, {} heavies, aux rides along ({aux_cost:.1} GB)",
        plan.n_packs, plan.n_heavies
    ));
    for warning in &plan.warnings {
        lines.push(format!("  # WARNING: {warning}"));
    }
    if !plan.excluded.is_empty() {
        lines.push(format!("  # NOT measured, excluded: {}", plan.excluded.join(", ")));
    }
    lines.push("  use: matrix".to_string());
    lines.push("  settings:".to_string());
    lines.push("    matrix:".to_string());
    if !plan.vars.is_empty() {
        lines.push("      vars:".to_string());
        for (alias, id) in &plan.vars {
            lines.push(format!("        {alias}: {id}"));
        }
    }
    if !plan.evict_costs.is_empty() {
        lines.push(
            "      evict_costs:   # higher = costlier to evict = prefer to keep; set in \
             [evict_costs] (llama-matrix.toml)"
                .to_string(),
        );
        for (id, cost) in &plan.evict_costs {
            lines.push(format!("        {id}: {cost}"));
        }
    }
    lines.push("      sets:".to_string());
    for set in &plan.sets {
        lines.push(format!("        {}: \"{}\"   # {}", set.name, set.expr, set.comment));
    }
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

/// The block as a standalone YAML document (`routing:` + the router subtree), for
/// `build`'s preview and `--out`.
pub fn render(plan: &MatrixPlan) -> String {
    let mut text = String::from("routing:\n");
    for line in render_router(plan).lines() {
        text.push_str(&format!("  {line}\n"));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{build, BuildInput, ModelFootprint};
    use crate::model::ModelType;
    use crate::policy::Policy;

    #[test]
    fn renders_a_well_formed_block() {
        let models = vec![
            ModelFootprint {
                host_gb: None,
                cache_gb: 0.0,
                holds_cache: false,
                cache_flag: "-cram",
                occupies_slot: true,
                id: "embed".into(),
                model_type: ModelType::Embed,
                primary_file: Some("/e.gguf".into()),
                d_total: 7.0,
            },
            ModelFootprint {
                host_gb: None,
                cache_gb: 0.0,
                holds_cache: false,
                cache_flag: "-cram",
                occupies_slot: true,
                id: "chat".into(),
                model_type: ModelType::Llm,
                primary_file: Some("/c.gguf".into()),
                d_total: 30.0,
            },
        ];
        let plan = build(&BuildInput {
            host: None,
            models: &models,
            policy: &Policy::default(),
            baseline: 0.16,
            budget: 100.0,
        })
        .unwrap();
        let text = render(&plan);

        assert!(text.starts_with("routing:\n  router:\n"));
        assert!(text.contains("    use: matrix\n"));
        assert!(text.contains("      matrix:\n"));
        assert!(text.contains("        sets:"));
        assert!(text.contains("aux:"));
        assert!(text.ends_with('\n'));
        let parsed: serde_yaml::Value = serde_yaml::from_str(&text).unwrap();
        assert_eq!(parsed["routing"]["router"]["use"], "matrix");
        // Both models carry a cost, and the block says where the numbers come from.
        assert!(text.contains("        evict_costs:"));
        assert!(text.contains("[evict_costs]"));
        for (id, cost) in &plan.evict_costs {
            assert!(text.contains(&format!("          {id}: {cost}")), "{id} missing a cost line");
        }
        // Every rendered set line stays inside a quoted expression.
        for set in &plan.sets {
            assert!(text.contains(&format!("{}: \"", set.name)));
        }
    }
}

