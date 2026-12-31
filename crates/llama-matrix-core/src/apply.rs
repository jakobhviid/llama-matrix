//! Write the generated routing into the live llama-swap `config.yaml`, then let
//! `-watch-config` hot-reload it. The live config is written in exactly one place,
//! here (Principle #5): always after a backup, always by YAML structure (see
//! [`crate::yaml_edit`]), always in place, and with a liveness check after the write.
//!
//! What is written is the `routing.router` subtree and, under the capacity router,
//! each model stanza's `capacities` and `evict_cost`. A legacy top-level `matrix:` or
//! `groups:` is removed in the same write, since llama-swap refuses a config with both.

use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use anyhow::{bail, Context, Result};

use crate::plan::Planned;
use crate::yaml_edit::{self, Generated};

/// What the write did, and whether the reload verified.
pub struct ApplyResult {
    pub backup: PathBuf,
    pub verified: bool,
    pub note: String,
    pub llama_swap_version: Option<u32>,
    pub removed_legacy: Vec<String>,
    /// A warning to show, when the running llama-swap could not be checked.
    pub version_warning: Option<String>,
}

/// The new config text for `planned`, without writing anything.
pub fn edited_text(config_text: &str, planned: &Planned) -> Result<yaml_edit::Edited> {
    let generated = Generated { router: Some(planned.router_text()), model_keys: planned.model_lines() };
    yaml_edit::apply_generated(config_text, &generated)
}

/// Back up the config and write the plan into it. The running llama-swap is asked
/// for its version first: a release too old for the router refuses the write, and
/// one that cannot be read is a warning. With `verify`, the write is followed by a
/// **liveness check only** (it pings `/v1/models`, loads nothing) and rolled back if
/// the service stops answering.
pub fn apply(config_path: &Path, planned: &Planned, endpoint: &str, verify: bool) -> Result<ApplyResult> {
    let original = std::fs::read_to_string(config_path)
        .with_context(|| format!("reading {}", config_path.display()))?;
    let edited = edited_text(&original, planned)
        .with_context(|| format!("editing {}", config_path.display()))?;

    let version = llama_swap_version(endpoint);
    let needed = planned.min_llama_swap();
    let version_warning = match version {
        Some(found) if found < needed => bail!(
            "llama-swap at {endpoint} is v{found}; `router = \"{}\"` needs v{needed} or later. \
             Upgrade llama-swap, or set `router = \"matrix\"` (v{MIN_MATRIX_VERSION} or later)",
            planned.router()
        ),
        Some(_) => None,
        None => Some(format!(
            "could not read the llama-swap version from {endpoint}/api/version; \
             `router = \"{}\"` needs v{needed} or later",
            planned.router()
        )),
    };

    let backup = PathBuf::from(format!("{}.pre-matrix.bak", config_path.display()));
    std::fs::write(&backup, &original)
        .with_context(|| format!("writing backup {}", backup.display()))?;
    // `fs::write` truncates and rewrites the same file, so a bind mount or a watcher
    // on the inode keeps seeing it.
    std::fs::write(config_path, &edited.text)
        .with_context(|| format!("writing {}", config_path.display()))?;

    let done = |verified: bool, note: &str| ApplyResult {
        backup: backup.clone(),
        verified,
        note: note.to_string(),
        llama_swap_version: version,
        removed_legacy: edited.removed_legacy.clone(),
        version_warning: version_warning.clone(),
    };

    if !verify {
        return Ok(done(false, "written (verify skipped); llama-swap hot-reloads on its own"));
    }

    let agent = ureq::builder().timeout(Duration::from_secs(8)).build();
    let models_url = format!("{endpoint}/v1/models");
    if agent.get(&models_url).call().is_err() {
        return Ok(done(false, "written; endpoint unreachable, verify the reload manually"));
    }

    // Give -watch-config time to poll and reload, then confirm it still serves. A
    // rejected config leaves the old one live (still 200), so this proves the
    // service survived, not that the new routing loaded: its log says that.
    thread::sleep(Duration::from_secs(3));
    match agent.get(&models_url).call() {
        Ok(response) if response.status() == 200 => Ok(done(
            true,
            "written; llama-swap still serving (liveness check: confirm the reload in its log)",
        )),
        _ => {
            std::fs::write(config_path, &original)
                .with_context(|| format!("rolling back {}", config_path.display()))?;
            bail!("llama-swap stopped serving after the write; rolled back to the backup");
        }
    }
}

/// The oldest llama-swap that reads what `router = "capacity"` writes: the capacity
/// router arrived in v267.
pub const MIN_CAPACITY_VERSION: u32 = 267;

/// The oldest llama-swap that reads what `router = "matrix"` writes: the
/// `routing.router` form, and a matrix solved without an expansion limit (v244).
pub const MIN_MATRIX_VERSION: u32 = 244;

/// The running llama-swap's release number (`v286` is 286), from `GET /api/version`.
/// `None` when the endpoint does not answer it: unreachable, a build too old to have
/// the route, or one that requires an operator sign-in for it.
pub fn llama_swap_version(endpoint: &str) -> Option<u32> {
    let agent = ureq::builder().timeout(Duration::from_secs(5)).build();
    let body: serde_json::Value = agent
        .get(&format!("{endpoint}/api/version"))
        .call()
        .ok()?
        .into_json()
        .ok()?;
    parse_version(body.get("version")?.as_str()?)
}

/// `v286`, `286` or `v286-3-gabc` to 286. A development build without a release
/// number is `None`.
fn parse_version(version: &str) -> Option<u32> {
    let digits: String = version
        .trim_start_matches('v')
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

#[cfg(test)]
mod version_tests {
    use super::parse_version;

    #[test]
    fn a_release_number_is_read_from_the_version_string() {
        assert_eq!(parse_version("v286"), Some(286));
        assert_eq!(parse_version("267"), Some(267));
        assert_eq!(parse_version("v286-3-gabc123"), Some(286));
        assert_eq!(parse_version("dev"), None);
    }
}
