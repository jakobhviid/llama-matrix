//! One reproducing test per confirmed bug, at the level the bug was observed.
//!
//! Separate from `cli.rs` on purpose. `cli.rs` says what the CLI is *supposed* to do;
//! this file says what it once did *wrong*, and each test carries the observation that
//! produced it. A test here failing means a fixed bug came back, which is a different
//! and more alarming thing than a feature test failing.
//!
//! A bug that is only visible inside one function gets its reproducing test next to
//! that function instead; these are the ones an operator could see.

use std::fs;
use std::path::Path;

use assert_cmd::Command;
use llama_matrix_core::param_hash::param_hash;

/// A roster of `count` equal-sized LLMs that cannot all co-reside, plus one aux model,
/// so the builder produces many maximal packs and every one of them rides along with
/// aux. Returns the working directory's path, already populated.
fn crowded_roster(dir: &Path, count: usize, unconfirmed_aux: bool) {
    let llm_cmd = |index: usize| format!("/app/llama-server -m /models/m{index}.gguf -c 4096");
    let aux_cmd = "/app/llama-server -m /models/e.gguf --embedding --pooling last -c 8192";

    let mut config = String::from("models:\n");
    for index in 0..count {
        config.push_str(&format!("  \"m{index}\":\n    cmd: \"{}\"\n", llm_cmd(index)));
    }
    config.push_str(&format!("  \"embed\":\n    cmd: \"{aux_cmd}\"\n"));
    fs::write(dir.join("config.yaml"), config).unwrap();
    fs::write(dir.join("llama-matrix.toml"), "router = \"matrix\"\nbudget = 100.0\nmargin = 4.0\n").unwrap();

    let measurements = dir.join("measurements");
    fs::create_dir_all(&measurements).unwrap();
    fs::write(measurements.join("_box.json"), r#"{"baseline":0.16,"detected_total":100.0}"#)
        .unwrap();
    for index in 0..count {
        // 20 GB each: four fit under the 96 GB ceiling, five do not, so the pack count
        // is combinatorial rather than one.
        fs::write(
            measurements.join(format!("m{index}.json")),
            format!(
                r#"{{"type":"llm","file":"/models/m{index}.gguf","measurements":{{"{}":{{"status":"ok","d_total":20.0,"allocation_confirmed":true}}}}}}"#,
                param_hash(&llm_cmd(index))
            ),
        )
        .unwrap();
    }
    let confirmed = if unconfirmed_aux { "" } else { r#","allocation_confirmed":true"# };
    fs::write(
        measurements.join("embed.json"),
        format!(
            r#"{{"type":"embed","file":"/models/e.gguf","measurements":{{"{}":{{"status":"ok","d_total":5.0{confirmed}}}}}}}"#,
            param_hash(aux_cmd)
        ),
    )
    .unwrap();
}

/// A build warning named every set that depended on an unconfirmed footprint. One
/// unconfirmed **aux** model rides along in all of them, so on a 25-model roster the
/// warning listed 224 set names: 3.5 KB, unreadable in a terminal, and copied verbatim
/// into `config.yaml` as a single comment line by `matrix::render`.
///
/// Fixed in 9523042. Past eight names the warning reports the ratio instead.
#[test]
fn a_warning_does_not_list_every_pack_by_name() {
    let dir = tempfile::tempdir().unwrap();
    crowded_roster(dir.path(), 8, true);

    let output = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .arg("build")
        .assert()
        .success();
    let block = String::from_utf8(output.get_output().stdout.clone()).unwrap();

    let warning = block
        .lines()
        .find(|line| line.contains("without confirming"))
        .expect("an unconfirmed aux footprint must warn");
    // The test is only meaningful if the roster is combinatorial: with one pack there
    // is no roll-call to avoid. Eight 20 GB units under a 96 GB ceiling pack four at a
    // time, so this is C(8,4) = 70 maximal packs.
    let packs = block.lines().filter(|line| line.trim_start().starts_with("pack")).count();
    assert!(packs > 8, "the fixture must produce many packs to be a regression, got {packs}");
    assert!(
        warning.contains("declared sets"),
        "the warning should report a ratio, not a roll-call: {warning}"
    );
    // The roll-call was the defect. Nine names is already past the bound.
    let named = (0..70).filter(|index| warning.contains(&format!("pack{index}"))).count();
    assert!(named <= 8, "warning names {named} packs individually: {warning}");
    assert!(warning.len() < 400, "warning is {} chars: {warning}", warning.len());
}

/// `strategy` was retired when `[groups]` became authoritative, but three build
/// warnings and the `configure` help still told the reader to set it. Advice from the
/// tool IS documentation, and it outranks the docs: an agent reading
/// "reduce it with `strategy = \"family\"`" put the dead key back into a live config
/// twice, correctly citing the tool as its source.
///
/// Fixed in the commit adding this test. A retired setting has to leave every surface
/// that names it, not only the prose.
#[test]
fn no_surface_tells_you_to_set_a_retired_setting() {
    let surfaces = [vec!["--llm"], vec!["configure", "--help"], vec!["--help"], vec!["build", "--help"]];
    for args in surfaces {
        let output = Command::cargo_bin("llama-matrix")
            .unwrap()
            .args(&args)
            .output()
            .unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        for dead in ["strategy = \"family\"", "strategy = \"flat\"", "configure set strategy"] {
            assert!(
                !text.contains(dead),
                "`llama-matrix {}` still tells the reader to set `{dead}`",
                args.join(" ")
            );
        }
    }

    // …and it is not settable, so following such advice fails loudly rather than
    // writing a key nothing reads.
    Command::cargo_bin("llama-matrix")
        .unwrap()
        .args(["configure", "set", "strategy", "family"])
        .assert()
        .failure();
}

/// `allocation_confirmed` asks whether the load-trigger finished. A hand-set proxy
/// entry never loads, so it could never answer, and the build carried an unconfirmed
/// warning no amount of measuring could clear. Because such a model is usually aux, it
/// rode along in every set: 224 of 229 named, every build, forever.
///
/// Fixed in 5d106b6. A hand-set footprint is reported as a declaration instead.
#[test]
fn a_hand_set_proxy_does_not_warn_as_unconfirmed_forever() {
    let dir = tempfile::tempdir().unwrap();
    crowded_roster(dir.path(), 4, false);

    // A fronted service with a placeholder `cmd`: no GPU of its own, footprint written
    // by hand under a key of the operator's choosing rather than a param-hash.
    let config = fs::read_to_string(dir.path().join("config.yaml")).unwrap();
    fs::write(
        dir.path().join("config.yaml"),
        format!("{config}  \"tts-1\":\n    cmd: \"sleep infinity\"\n"),
    )
    .unwrap();
    fs::write(
        dir.path().join("measurements/tts-1.json"),
        r#"{"type":"tts-proxy","measurements":{"manual":{"status":"ok","d_total":0.1}}}"#,
    )
    .unwrap();

    let output = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .arg("build")
        .assert()
        .success();
    let block = String::from_utf8(output.get_output().stdout.clone()).unwrap();

    assert!(
        !block.contains("without confirming"),
        "a hand-set proxy must not read as an unconfirmed measurement:\n{block}"
    );
    assert!(block.contains("tts-1"), "the proxy is still in the matrix:\n{block}");
}

/// The roster from issue #5: one large LLM, an aux model, and six image models on a
/// 107.5 GB ceiling, measured as observed. `group` declares the image models as one
/// `[groups]` entry.
fn llm_beside_images(dir: &Path, group: bool) {
    let llm_cmd = "/app/llama-server -m /models/chat.gguf -c 4096";
    let aux_cmd = "/app/llama-server -m /models/e.gguf --embedding -c 8192";
    let image_cmd = |id: &str| format!("/opt/sdcpp/bin/sd-server --diffusion-model /sd/{id}.gguf");
    let images = [
        ("img643", 6.43),
        ("img734", 7.34),
        ("img798", 7.98),
        ("img853", 8.53),
        ("img877", 8.77),
        ("img2115", 21.15),
    ];

    let mut config = format!(
        "models:\n  \"chat\":\n    cmd: \"{llm_cmd}\"\n  \"embed\":\n    cmd: \"{aux_cmd}\"\n"
    );
    for (id, _) in images {
        config.push_str(&format!("  \"{id}\":\n    cmd: \"{}\"\n", image_cmd(id)));
    }
    fs::write(dir.join("config.yaml"), config).unwrap();
    let mut policy = String::from("router = \"matrix\"\nbudget = 111.5\nmargin = 4.0\n");
    if group {
        let members: Vec<String> = images.iter().map(|(id, _)| format!("\"{id}\"")).collect();
        policy.push_str(&format!("\n[groups]\nimages = [{}]\n", members.join(", ")));
    }
    fs::write(dir.join("llama-matrix.toml"), policy).unwrap();

    let measurements = dir.join("measurements");
    fs::create_dir_all(&measurements).unwrap();
    fs::write(measurements.join("_box.json"), r#"{"baseline":0.0,"detected_total":128.0}"#)
        .unwrap();
    let record = |kind: &str, file: &str, cmd: &str, gb: f64| {
        format!(
            r#"{{"type":"{kind}","file":"{file}","measurements":{{"{}":{{"status":"ok","d_total":{gb},"allocation_confirmed":true}}}}}}"#,
            param_hash(cmd)
        )
    };
    fs::write(measurements.join("chat.json"), record("llm", "/models/chat.gguf", llm_cmd, 87.25))
        .unwrap();
    fs::write(measurements.join("embed.json"), record("embed", "/models/e.gguf", aux_cmd, 1.9))
        .unwrap();
    for (id, gb) in images {
        fs::write(
            measurements.join(format!("{id}.json")),
            record("image", &format!("/sd/{id}.gguf"), &image_cmd(id), gb),
        )
        .unwrap();
    }
}

/// The `matrix:` set lines `build` prints for this directory.
fn built_sets(dir: &Path) -> Vec<String> {
    let output = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir)
        .arg("build")
        .assert()
        .success();
    String::from_utf8(output.get_output().stdout.clone())
        .unwrap()
        .lines()
        .filter(|line| line.trim_start().split(':').nth(1).is_some_and(|rest| rest.trim_start().starts_with('"')))
        .map(str::to_string)
        .collect()
}

/// Does some declared set put `a` and `b` in memory together? They must be named in
/// different `&` terms of the set's expression: two members of one `(x | y)`
/// alternation are one or the other, never both.
fn declares_together(sets: &[String], a: &str, b: &str) -> bool {
    sets.iter().any(|line| {
        let expr = line.split('#').next().unwrap_or("");
        let expr = expr.split_once(':').map_or("", |(_, expr)| expr);
        let term_naming = |id: &str| {
            expr.split('&').position(|term| {
                term.split(|c: char| c.is_whitespace() || matches!(c, '|' | '(' | ')' | '"'))
                    .any(|token| token == id)
            })
        };
        matches!((term_naming(a), term_naming(b)), (Some(x), Some(y)) if x != y)
    })
}

/// With no image group, an LLM got one image set filled smallest first: `chat` with
/// the two smallest images, 13.8 GB of its 18.35 GB headroom. Every other image fits
/// beside it on its own, and was never declared with it, so a request for the
/// deployment's default image model (8.77 GB) evicted the most-used LLM.
///
/// Observed on a live roster, reported as issue #5.
#[test]
fn every_image_that_fits_beside_an_llm_is_declared_with_it() {
    let dir = tempfile::tempdir().unwrap();
    llm_beside_images(dir.path(), false);
    let sets = built_sets(dir.path());
    for image in ["img643", "img734", "img798", "img853", "img877"] {
        assert!(declares_together(&sets, "chat", image), "chat & {image} fits but is not declared:\n{}", sets.join("\n"));
    }
    assert!(!declares_together(&sets, "chat", "img2115"), "21.15 GB does not fit beside chat");
    // Two of the five always fit together (largest pair 17.3 GB), three never do.
    assert!(declares_together(&sets, "img853", "img877"));
}

/// With the images in one `[groups]` entry, the group was a single slot sized by its
/// largest member, 21.15 GB. That does not fit beside `chat`, so `chat` got no image
/// pairing at all, although each of the five smaller members fits on its own.
///
/// Observed on a live roster, reported as issue #5.
#[test]
fn a_group_too_large_beside_an_llm_narrows_to_the_members_that_fit() {
    let dir = tempfile::tempdir().unwrap();
    llm_beside_images(dir.path(), true);
    let sets = built_sets(dir.path());
    for image in ["img643", "img734", "img798", "img853", "img877"] {
        assert!(declares_together(&sets, "chat", image), "chat & {image} fits but is not declared:\n{}", sets.join("\n"));
    }
    assert!(!declares_together(&sets, "chat", "img2115"), "21.15 GB does not fit beside chat");
    // Still one image at a time: no set holds two members of the group.
    assert!(!declares_together(&sets, "img853", "img877"), "{}", sets.join("\n"));
}

/// The host-RAM check assumed `host_cache_gb` (8 GB) of prompt cache for every server
/// whose command stated no `-cram`. A Gufo LLM states its cache as
/// `--cache-ram-bytes` (here 2.5 GiB), and Gufo's embedding and rerank servers hold
/// none, so the set of all three was costed at 26.5 GB of cache instead of 2.5, and
/// `on_host_overflow = "exclude"` dropped it. The warning blamed the two task
/// servers and suggested a `-cram` they do not accept.
///
/// Observed on a live roster, reported as issue #3.
#[test]
fn a_gufo_prompt_cache_is_costed_from_its_own_flag() {
    let dir = tempfile::tempdir().unwrap();
    let llm_cmd = "gufo serve llm -i 127.0.0.1 -p 9029 -m /models/chat.gguf -c 65536 --cache-ram-bytes 2684354560 --served-model-name chat";
    let embed_cmd = "gufo serve embedding -i 127.0.0.1 -p 9032 -m /models/emb";
    let rerank_cmd = "gufo serve rerank -i 127.0.0.1 -p 9033 -m /models/rr";
    fs::write(
        dir.path().join("config.yaml"),
        format!(
            "models:\n  \"chat\":\n    cmd: >\n      {llm_cmd}\n    # a comment inside the stanza\n  \"emb\":\n    cmd: \"{embed_cmd}\"\n  \"rr\":\n    cmd: \"{rerank_cmd}\"\n"
        ),
    )
    .unwrap();
    fs::write(
        dir.path().join("llama-matrix.toml"),
        "router = \"matrix\"\nbudget = 100.0\nmargin = 4.0\non_host_overflow = \"exclude\"\n",
    )
    .unwrap();
    let measurements = dir.path().join("measurements");
    fs::create_dir_all(&measurements).unwrap();
    // Host: 64 GB less a 4 GB margin, 4 GB held with nothing loaded.
    fs::write(
        measurements.join("_box.json"),
        r#"{"baseline":0.0,"detected_total":100.0,"host_total":64.0,"host_baseline":4.0}"#,
    )
    .unwrap();
    for (id, kind, cmd, gb, host) in [
        ("chat", "llm", llm_cmd, 40.0, 40.0),
        ("emb", "embed", embed_cmd, 1.0, 1.0),
        ("rr", "rerank", rerank_cmd, 1.0, 1.0),
    ] {
        fs::write(
            measurements.join(format!("{id}.json")),
            format!(
                r#"{{"type":"{kind}","file":null,"measurements":{{"{}":{{"status":"ok","d_total":{gb},"d_host":{host},"allocation_confirmed":true}}}}}}"#,
                param_hash(cmd)
            ),
        )
        .unwrap();
    }

    let output = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .arg("build")
        .assert()
        .success();
    let block = String::from_utf8(output.get_output().stdout.clone()).unwrap();
    assert!(!block.contains("HOST RAM"), "{block}");
    let sets = built_sets(dir.path());
    assert!(
        sets.iter().any(|line| line.contains("chat") && line.contains("+aux")),
        "chat with the two task servers fits the host: {}",
        sets.join("\n")
    );

    // The capacity router charges the same cache: chat's `ram` is its 40 GB host
    // footprint plus the 2.5 GiB its flag states, in MiB.
    fs::write(
        dir.path().join("llama-matrix.toml"),
        "budget = 100.0\nmargin = 4.0\non_host_overflow = \"exclude\"\n",
    )
    .unwrap();
    let output = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .arg("build")
        .assert()
        .success();
    let preview = String::from_utf8(output.get_output().stdout.clone()).unwrap();
    assert!(preview.contains("ram: 43520"), "{preview}");
}

/// A 1.25-era `[types]` entry typed two Gufo servers (`gufo serve decision`, `gufo
/// serve tts`) as `tts-proxy`, so the capacity plan charged each `ram: 0, models: 0`
/// although llama-swap runs both as real processes. Nothing said so; it surfaced only
/// when someone compared the plan to the box.
///
/// Observed on a live roster under 2.0.0.
#[test]
fn a_real_server_typed_as_a_proxy_is_named() {
    let dir = tempfile::tempdir().unwrap();
    crowded_roster(dir.path(), 2, false);
    let tts_cmd = "gufo serve tts -i 127.0.0.1 -p 9040 -m /models/tts";
    let config = fs::read_to_string(dir.path().join("config.yaml")).unwrap();
    fs::write(dir.path().join("config.yaml"), format!("{config}  \"voice\":\n    cmd: \"{tts_cmd}\"\n"))
        .unwrap();
    let toml = fs::read_to_string(dir.path().join("llama-matrix.toml")).unwrap();
    fs::write(
        dir.path().join("llama-matrix.toml"),
        format!("{}\n[types]\n\"voice\" = \"tts-proxy\"\n", toml.replace("router = \"matrix\"\n", "")),
    )
    .unwrap();
    fs::write(
        dir.path().join("measurements/voice.json"),
        r#"{"type":"tts-proxy","measurements":{"manual":{"status":"ok","d_total":7.5}}}"#,
    )
    .unwrap();

    let output = Command::cargo_bin("llama-matrix")
        .unwrap()
        .current_dir(dir.path())
        .arg("build")
        .assert()
        .success();
    let stderr = String::from_utf8(output.get_output().stderr.clone()).unwrap();
    assert!(stderr.contains("`voice` is typed `tts-proxy`"), "{stderr}");
}

/// `build --apply --no-verify` said "could not fully verify the reload" on every apply
/// after the first, although verifying was what the flag had switched off.
///
/// Observed under 2.0.0, applying capacity, then matrix, then capacity to a copy.
#[test]
fn no_verify_never_warns_that_it_could_not_verify() {
    let dir = tempfile::tempdir().unwrap();
    crowded_roster(dir.path(), 2, false);
    fs::write(
        dir.path().join("llama-matrix.toml"),
        "budget = 100.0\nmargin = 4.0\nendpoint = \"http://127.0.0.1:59999\"\n",
    )
    .unwrap();
    for _ in 0..2 {
        let output = Command::cargo_bin("llama-matrix")
            .unwrap()
            .current_dir(dir.path())
            .args(["build", "--apply", "--no-verify"])
            .assert()
            .success();
        let stderr = String::from_utf8(output.get_output().stderr.clone()).unwrap();
        assert!(!stderr.contains("could not fully verify"), "{stderr}");
    }
}
