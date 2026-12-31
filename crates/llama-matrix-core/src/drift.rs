//! What `drift` compares: the routing a live `config.yaml` carries against what a
//! fresh `build` would write, as flat `path = value` entries so the difference can be
//! listed entry by entry rather than reported as "differs".
//!
//! Both sides are reduced to the same paths: `routing.router.*` (the router choice,
//! pools, matrix sets and costs), `models.<id>.capacities.<pool>` and
//! `models.<id>.evict_cost`, and a legacy top-level `matrix.*`. Comments never take
//! part, so the live figures in a generated header (the baseline, the host totals)
//! cannot make an unchanged plan read as drifted.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde_yaml::Value;

/// One entry that differs. `live` is `None` for an addition, `fresh` for a removal.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Change {
    pub path: String,
    pub live: Option<String>,
    pub fresh: Option<String>,
}

/// The routing entries of a live config: its `routing.router` subtree, a legacy
/// top-level `matrix:`, and each model's `capacities` and `evict_cost`.
pub fn live_entries(config_text: &str) -> Result<BTreeMap<String, String>> {
    let config: Value = serde_yaml::from_str(config_text).context("parsing the llama-swap config")?;
    let mut entries = BTreeMap::new();
    if let Some(router) = config.get("routing").and_then(|routing| routing.get("router")) {
        flatten(router, "routing.router", &mut entries);
    }
    if let Some(matrix) = config.get("matrix") {
        flatten(matrix, "matrix", &mut entries);
    }
    if let Some(models) = config.get("models").and_then(Value::as_mapping) {
        for (id, stanza) in models {
            let id = scalar(id);
            for key in ["capacities", "evict_cost"] {
                if let Some(value) = stanza.get(key) {
                    flatten(value, &format!("models.{id}.{key}"), &mut entries);
                }
            }
        }
    }
    Ok(entries)
}

/// Models the live config runs under the capacity router with no `capacities`.
/// llama-swap charges an omitted usage as zero, so such a model (typically one added
/// after the last apply) loads beside anything, and `-validate` accepts it. Empty
/// when the live router is not capacity.
pub fn uncharged(config_text: &str) -> Result<Vec<String>> {
    let config: Value = serde_yaml::from_str(config_text).context("parsing the llama-swap config")?;
    let router = config.get("routing").and_then(|routing| routing.get("router"));
    if router.and_then(|router| router.get("use")).and_then(Value::as_str) != Some("capacity") {
        return Ok(Vec::new());
    }
    Ok(config
        .get("models")
        .and_then(Value::as_mapping)
        .map(|models| {
            models
                .iter()
                .filter(|(_, stanza)| stanza.get("capacities").is_none())
                .map(|(id, _)| scalar(id))
                .collect()
        })
        .unwrap_or_default())
}

/// The entries a fresh build would write: the `router:` subtree text and each
/// model's generated lines.
pub fn fresh_entries(
    router: &str,
    model_lines: &indexmap::IndexMap<String, Vec<String>>,
) -> Result<BTreeMap<String, String>> {
    let mut entries = BTreeMap::new();
    let parsed: Value = serde_yaml::from_str(router).context("parsing the generated router")?;
    if let Some(router) = parsed.get("router") {
        flatten(router, "routing.router", &mut entries);
    }
    for (id, lines) in model_lines {
        let stanza: Value =
            serde_yaml::from_str(&lines.join("\n")).context("parsing generated model keys")?;
        if let Some(mapping) = stanza.as_mapping() {
            for (key, value) in mapping {
                flatten(value, &format!("models.{id}.{}", scalar(key)), &mut entries);
            }
        }
    }
    Ok(entries)
}

/// Every entry that differs, in path order.
pub fn changes(live: &BTreeMap<String, String>, fresh: &BTreeMap<String, String>) -> Vec<Change> {
    let mut paths: Vec<&String> = live.keys().chain(fresh.keys()).collect();
    paths.sort();
    paths.dedup();
    paths
        .into_iter()
        .filter_map(|path| {
            let (live, fresh) = (live.get(path), fresh.get(path));
            (live != fresh).then(|| Change {
                path: path.clone(),
                live: live.cloned(),
                fresh: fresh.cloned(),
            })
        })
        .collect()
}

fn flatten(value: &Value, prefix: &str, out: &mut BTreeMap<String, String>) {
    match value {
        Value::Mapping(mapping) => {
            for (key, inner) in mapping {
                flatten(inner, &format!("{prefix}.{}", scalar(key)), out);
            }
        }
        Value::Sequence(items) => {
            for (index, inner) in items.iter().enumerate() {
                flatten(inner, &format!("{prefix}[{index}]"), out);
            }
        }
        other => {
            out.insert(prefix.to_string(), scalar(other));
        }
    }
}

fn scalar(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "null".to_string(),
        other => serde_yaml::to_string(other).unwrap_or_default().trim().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_is_listed_by_path_and_comments_do_not_count() {
        let live = live_entries(
            "models:\n  a:\n    cmd: x\n    capacities: {gpu: 10}\n    evict_cost: 31\n  \
             b:\n    cmd: y\nrouting:\n  router:\n    # baseline 0.16\n    use: capacity\n    \
             settings:\n      capacity:\n        pools: {gpu: 100}\n",
        )
        .unwrap();
        let mut lines = indexmap::IndexMap::new();
        lines.insert("a".to_string(), vec!["capacities: {gpu: 12}".to_string(), "evict_cost: 31".to_string()]);
        lines.insert("b".to_string(), vec!["capacities: {gpu: 5}".to_string(), "evict_cost: 2".to_string()]);
        let fresh = fresh_entries(
            "router:\n  # baseline 0.20\n  use: capacity\n  settings:\n    capacity:\n      pools:\n        gpu: 100\n",
            &lines,
        )
        .unwrap();
        let found = changes(&live, &fresh);
        let paths: Vec<&str> = found.iter().map(|change| change.path.as_str()).collect();
        assert_eq!(paths, ["models.a.capacities.gpu", "models.b.capacities.gpu", "models.b.evict_cost"]);
        assert_eq!(found[0].live.as_deref(), Some("10"));
        assert_eq!(found[0].fresh.as_deref(), Some("12"));
        assert_eq!(found[1].live, None);
    }

    #[test]
    fn a_model_without_capacities_under_the_capacity_router_is_uncharged() {
        let config = "models:\n  a:\n    cmd: x\n    capacities: {gpu: 1}\n  b:\n    cmd: y\n\
                      routing:\n  router:\n    use: capacity\n";
        assert_eq!(uncharged(config).unwrap(), ["b"]);
        assert!(uncharged(&config.replace("use: capacity", "use: matrix")).unwrap().is_empty());
    }

    #[test]
    fn a_legacy_matrix_reads_as_entries_the_fresh_build_removes() {
        let live = live_entries("models: {}\nmatrix:\n  sets:\n    pack1: \"a & b\"\n").unwrap();
        let fresh = fresh_entries("router:\n  use: capacity\n", &indexmap::IndexMap::new()).unwrap();
        let found = changes(&live, &fresh);
        assert!(found.iter().any(|change| change.path == "matrix.sets.pack1" && change.fresh.is_none()));
        assert!(found.iter().any(|change| change.path == "routing.router.use" && change.live.is_none()));
    }
}
