//! End-to-end CLI tests: drive the verbs against a synthetic working directory
//! (llama-swap config + llama-matrix.toml + a measurement store) and check what
//! they print and write.

use std::fs;
use std::path::Path;

use assert_cmd::Command;
use llama_matrix_core::param_hash::param_hash;

const CHAT_CMD: &str = "/app/llama-server -m /models/chat.gguf -ngl 99 -c 4096 -fa on";
const EMBED_CMD: &str = "/app/llama-server -m /models/e.gguf --embedding --pooling last -c 8192";

fn write_working_dir(dir: &Path) {
    fs::write(
        dir.join("config.yaml"),
        format!(
            r#"
models:
  "chat":
    cmd: "{CHAT_CMD}"
  "embed":
    cmd: "{EMBED_CMD}"
"#
        ),
    )
    .unwrap();
    fs::write(dir.join("llama-matrix.toml"), "budget = 100.0\n").unwrap();

    let measurements = dir.join("measurements");
    fs::create_dir_all(&measurements).unwrap();
    fs::write(
        measurements.join("_box.json"),
        r#"{"baseline":0.16,"detected_total":100.0}"#,
    )
    .unwrap();
    // Key each entry under the hash of its own command, exactly as `measure` does:
    // `build` selects by the *current* config's param-hash, and a hash miss is a
    // miss, so a placeholder key here would leave both models unmeasured.
    // `allocation_confirmed` is what `measure` writes when the load-trigger finished;
    // without it these would be unconfirmed footprints and `build` would warn.
    fs::write(
        measurements.join("chat.json"),
        format!(
            r#"{{"type":"llm","file":"/models/chat.gguf","measurements":{{"{}":{{"status":"ok","d_total":30.0,"load_s":20.0,"allocation_confirmed":true}}}}}}"#,
            param_hash(CHAT_CMD)
        ),
    )
    .unwrap();
    fs::write(
        measurements.join("embed.json"),
        format!(
            r#"{{"type":"embed","file":"/models/e.gguf","measurements":{{"{}":{{"status":"ok","d_total":7.0,"load_s":6.0,"allocation_confirmed":true}}}}}}"#,
            param_hash(EMBED_CMD)
        ),
    )
    .unwrap();
}

fn build(dir: &Path, args: &[&str]) -> (String, String) {
    let output = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir)
        .arg("build")
        .args(args)
        .assert()
        .success()
        .get_output()
        .clone();
    (String::from_utf8(output.stdout).unwrap(), String::from_utf8(output.stderr).unwrap())
}

/// The default router is capacity: one `gpu` pool, each model charged its footprint
/// in MiB (rounded up), aux charged nothing because it is reserved up front.
#[test]
fn build_emits_a_capacity_router_by_default() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());
    let (stdout, stderr) = build(dir.path(), &[]);
    assert!(stdout.contains("use: capacity"), "{stdout}");
    // 100 budget - 4 margin - 0.16 baseline - 7 aux = 88.84 GB, rounded down.
    assert!(stdout.contains("gpu: 90972"), "{stdout}");
    assert!(stdout.contains("capacities: {gpu: 30720}"), "{stdout}");
    assert!(stdout.contains("embed:   # aux"), "{stdout}");
    assert!(stdout.contains("capacities: {gpu: 0}"), "{stdout}");
    assert!(!stderr.contains("deprecated"), "{stderr}");
}

/// `router = "matrix"` still builds the matrix, and says it is deprecated.
#[test]
fn the_matrix_router_still_builds_and_is_marked_deprecated() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());
    fs::write(dir.path().join("llama-matrix.toml"), "router = \"matrix\"\nbudget = 100.0\n").unwrap();
    let (stdout, stderr) = build(dir.path(), &[]);
    let parsed: serde_yaml::Value = serde_yaml::from_str(&stdout).unwrap();
    assert_eq!(parsed["routing"]["router"]["use"].as_str(), Some("matrix"), "{stdout}");
    assert!(parsed["routing"]["router"]["settings"]["matrix"]["sets"]["aux"].is_string(), "{stdout}");
    assert!(stderr.contains("deprecated"), "{stderr}");
}

#[test]
fn build_json_reports_the_plan_for_its_router() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());
    let (text, _) = build(dir.path(), &["--json"]);
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["router"], "capacity", "{text}");
    assert_eq!(json["pools"]["gpu"], 90972, "{text}");
    assert_eq!(json["models"]["chat"]["capacities"]["gpu"], 30720, "{text}");
    assert_eq!(json["aux"][0], "embed", "{text}");

    fs::write(dir.path().join("llama-matrix.toml"), "router = \"matrix\"\nbudget = 100.0\n").unwrap();
    let (text, _) = build(dir.path(), &["--json"]);
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["router"], "matrix", "{text}");
    assert!(json["packs"].is_number(), "{text}");
    assert!(json["ceiling"].is_number(), "{text}");
}

/// A footprint recorded before the model finished allocating may be a fraction of
/// the truth, and under the default `on_unconfirmed = "warn"` it is still packed - so
/// the emitted block itself has to say so, and name the sets at risk. `exclude` and
/// `error` are the other two ends of the same knob.
#[test]
fn an_unconfirmed_footprint_is_flagged_in_the_block_and_can_be_excluded_or_refused() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());
    // Rewrite `chat` as an entry with no allocation confirmation (what every
    // pre-fix sweep wrote).
    fs::write(
        dir.path().join("measurements").join("chat.json"),
        format!(
            r#"{{"type":"llm","file":"/models/chat.gguf","measurements":{{"{}":{{"status":"ok","d_total":30.0,"load_s":20.0}}}}}}"#,
            param_hash(CHAT_CMD)
        ),
    )
    .unwrap();

    fs::write(dir.path().join("llama-matrix.toml"), "router = \"matrix\"\nbudget = 100.0\n").unwrap();
    // warn (default): emitted, with the warning and the dependent set names in the
    // block's comment header.
    let output = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .arg("build")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let block = String::from_utf8(output).unwrap();
    assert!(block.contains("# WARNING:"), "no warning in the block: {block}");
    assert!(block.contains("without confirming"), "{block}");
    assert!(block.contains("chat"), "{block}");
    // Every warning line must stay a single YAML comment line.
    for line in block.lines().filter(|line| line.contains("WARNING")) {
        assert!(line.trim_start().starts_with('#'), "warning broke out of a comment: {line}");
    }

    // --json exposes it as data, not only as prose.
    let json = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .args(["build", "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let json = String::from_utf8(json).unwrap();
    assert!(json.contains("\"unconfirmed\":[\"chat\"]"), "{json}");

    // exclude: the model leaves the matrix entirely.
    fs::write(
        dir.path().join("llama-matrix.toml"),
        "router = \"matrix\"\nbudget = 100.0\non_unconfirmed = \"exclude\"\n",
    )
    .unwrap();
    let excluded = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .arg("build")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let excluded = String::from_utf8(excluded).unwrap();
    assert!(excluded.contains("NOT measured, excluded: chat"), "{excluded}");
    for line in excluded.lines().filter(|line| line.trim_start().starts_with("pack")) {
        assert!(!line.contains("chat"), "excluded model still packed: {line}");
    }

    // error: refuse to build at all.
    fs::write(
        dir.path().join("llama-matrix.toml"),
        "router = \"matrix\"\nbudget = 100.0\non_unconfirmed = \"error\"\n",
    )
    .unwrap();
    Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .arg("build")
        .assert()
        .failure()
        .stderr(predicates::str::contains("without confirming"));
}

#[test]
fn build_without_measurements_errors_clearly() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("config.yaml"),
        "models:\n  \"chat\":\n    cmd: \"/app/llama-server -m /m.gguf -c 4096\"\n",
    )
    .unwrap();
    fs::write(dir.path().join("llama-matrix.toml"), "budget = 100.0\n").unwrap();
    Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .arg("build")
        .assert()
        .failure()
        .stderr(predicates::str::contains("no measurements"));
}

/// `validate` is GPU-touching, so what an end-to-end test can pin is the part that
/// runs before any of that: it refuses a set the config does not declare, and it
/// says so by name rather than picking some other set to load instead.
#[test]
fn validate_rejects_a_set_the_config_does_not_declare() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());

    Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .args(["validate", "--set", "no-such-pack"])
        .assert()
        .failure()
        .stderr(predicates::str::contains("no set named `no-such-pack`"));
}

#[test]
fn help_and_llm_work() {
    Command::cargo_bin("llama-matrix")
        .unwrap()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicates::str::contains("co-residency matrix"));
    Command::cargo_bin("llama-matrix")
        .unwrap()
        .arg("--llm")
        .assert()
        .success()
        .stdout(predicates::str::contains("SPEC"));
}

fn apply(dir: &Path, args: &[&str]) -> String {
    let output = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir)
        .args(["build", "--apply"])
        .args(args)
        .assert()
        .success()
        .get_output()
        .clone();
    String::from_utf8(output.stderr).unwrap() + &String::from_utf8(output.stdout).unwrap()
}

fn unreachable_endpoint(dir: &Path, extra: &str) {
    fs::write(
        dir.join("llama-matrix.toml"),
        format!("{extra}budget = 100.0\nendpoint = \"http://127.0.0.1:59999\"\n"),
    )
    .unwrap();
}

#[test]
fn build_apply_writes_the_router_and_model_keys_and_backs_up() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());
    // An unreachable endpoint: apply writes and backs up, warns that the version
    // could not be read, and skips the liveness check.
    unreachable_endpoint(dir.path(), "");
    let original = fs::read_to_string(dir.path().join("config.yaml")).unwrap();
    let said = apply(dir.path(), &[]);
    assert!(said.contains("could not read the llama-swap version"), "{said}");

    let config = fs::read_to_string(dir.path().join("config.yaml")).unwrap();
    let parsed: serde_yaml::Value = serde_yaml::from_str(&config).unwrap();
    assert_eq!(parsed["routing"]["router"]["use"].as_str(), Some("capacity"), "{config}");
    assert_eq!(parsed["models"]["chat"]["capacities"]["gpu"].as_i64(), Some(30720), "{config}");
    assert_eq!(parsed["models"]["chat"]["cmd"].as_str(), Some(CHAT_CMD), "{config}");
    assert!(config.contains(llama_matrix_core::yaml_edit::MODEL_MARKER), "{config}");
    assert_eq!(
        fs::read_to_string(dir.path().join("config.yaml.pre-matrix.bak")).unwrap(),
        original,
        "the backup is the config as it was"
    );
}

#[test]
fn build_apply_no_verify_writes_without_a_liveness_check() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());
    unreachable_endpoint(dir.path(), "");
    let said = apply(dir.path(), &["--no-verify"]);
    assert!(said.contains("verify skipped"), "{said}");
    assert!(fs::read_to_string(dir.path().join("config.yaml")).unwrap().contains("use: capacity"));
    assert!(dir.path().join("config.yaml.pre-matrix.bak").exists());
}

/// A config carrying the legacy top-level `matrix:` is migrated by the first apply:
/// llama-swap refuses both forms in one file, so the legacy block goes in the same
/// write that adds `routing.router`.
#[test]
fn apply_moves_a_legacy_matrix_under_routing_router() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());
    unreachable_endpoint(dir.path(), "");
    let config = fs::read_to_string(dir.path().join("config.yaml")).unwrap();
    fs::write(
        dir.path().join("config.yaml"),
        format!(
            "{config}\n# ==== GENERATED matrix block (llama-matrix) ====\n# old header\nmatrix:\n  sets:\n    old: \"chat\"\n"
        ),
    )
    .unwrap();

    let drift = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .args(["drift", "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let drift: serde_json::Value = serde_json::from_slice(&drift).unwrap();
    assert_eq!(drift["legacy_matrix"], true, "{drift}");
    assert_eq!(drift["in_sync"], false, "{drift}");

    let said = apply(dir.path(), &["--no-verify"]);
    assert!(said.contains("removed the legacy top-level `matrix:`"), "{said}");
    let config = fs::read_to_string(dir.path().join("config.yaml")).unwrap();
    let parsed: serde_yaml::Value = serde_yaml::from_str(&config).unwrap();
    assert!(parsed.get("matrix").is_none(), "{config}");
    assert!(!config.contains("GENERATED matrix block"), "{config}");
    assert_eq!(parsed["routing"]["router"]["use"].as_str(), Some("capacity"), "{config}");
}

/// `router = "matrix"` is the one-key rollback: the next apply writes the matrix
/// router and removes the per-model capacity keys.
#[test]
fn moving_back_to_the_matrix_router_removes_the_capacity_keys() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());
    unreachable_endpoint(dir.path(), "");
    apply(dir.path(), &["--no-verify"]);
    unreachable_endpoint(dir.path(), "router = \"matrix\"\n");
    apply(dir.path(), &["--no-verify"]);
    let config = fs::read_to_string(dir.path().join("config.yaml")).unwrap();
    let parsed: serde_yaml::Value = serde_yaml::from_str(&config).unwrap();
    assert_eq!(parsed["routing"]["router"]["use"].as_str(), Some("matrix"), "{config}");
    assert!(parsed["models"]["chat"].get("capacities").is_none(), "{config}");
    assert!(!config.contains(llama_matrix_core::yaml_edit::MODEL_MARKER), "{config}");
}

#[test]
fn setup_writes_a_starter_config() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("config.yaml"),
        "models:\n  \"a\":\n    cmd: \"/app/llama-server -m /m.gguf -c 4096\"\n",
    )
    .unwrap();
    Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .arg("setup")
        .assert()
        .success();
    let toml = fs::read_to_string(dir.path().join("llama-matrix.toml")).unwrap();
    assert!(toml.contains("endpoint"));
    assert!(toml.contains("config = \"config.yaml\""));
}

fn drift_json(dir: &Path) -> serde_json::Value {
    let output = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir)
        .args(["drift", "--json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    serde_json::from_slice(&output).unwrap()
}

#[test]
fn drift_detects_missing_then_synced_then_changed_routing() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());
    unreachable_endpoint(dir.path(), "");

    let doc = drift_json(dir.path());
    assert_eq!(doc["has_routing"], false, "{doc}");
    assert_eq!(doc["in_sync"], false, "{doc}");

    apply(dir.path(), &["--no-verify"]);
    let doc = drift_json(dir.path());
    assert_eq!(doc["in_sync"], true, "{doc}");
    assert_eq!(doc["router"], "capacity", "{doc}");

    // A re-measured footprint changes one value, and drift names it.
    let measurement = dir.path().join("measurements").join("chat.json");
    let text = fs::read_to_string(&measurement).unwrap();
    fs::write(&measurement, text.replace("\"d_total\":30.0", "\"d_total\":31.0")).unwrap();
    let doc = drift_json(dir.path());
    assert_eq!(doc["in_sync"], false, "{doc}");
    let changes = doc["changes"].as_array().unwrap();
    assert_eq!(changes.len(), 1, "{doc}");
    assert_eq!(changes[0]["path"], "models.chat.capacities.gpu", "{doc}");
    assert_eq!(changes[0]["live"], "30720", "{doc}");
    assert_eq!(changes[0]["fresh"], "31744", "{doc}");
}

/// llama-swap reads an omitted `capacities` as zero, so a model added after the last
/// apply loads beside anything. `drift` names it, and `--check` turns any drift into
/// exit status 2 for scripts.
#[test]
fn drift_names_a_model_the_capacity_router_charges_nothing() {
    let dir = tempfile::tempdir().unwrap();
    write_working_dir(dir.path());
    unreachable_endpoint(dir.path(), "");
    apply(dir.path(), &["--no-verify"]);
    Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .args(["drift", "--check"])
        .assert()
        .code(0);

    let config = fs::read_to_string(dir.path().join("config.yaml")).unwrap();
    fs::write(
        dir.path().join("config.yaml"),
        config.replace("models:\n", "models:\n  \"late\":\n    cmd: \"/app/llama-server -m /models/late.gguf\"\n"),
    )
    .unwrap();
    let doc = drift_json(dir.path());
    assert_eq!(doc["uncharged"][0], "late", "{doc}");
    assert_eq!(doc["in_sync"], false, "{doc}");
    Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .args(["drift", "--check"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("charges them nothing"));
}
