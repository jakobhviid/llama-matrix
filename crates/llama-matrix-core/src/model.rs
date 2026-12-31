//! The per-model record derived from a llama-swap config entry, and the pure
//! helpers that classify it. Everything here operates on an **already
//! macro-expanded** command string (see `config`).

use crate::param_hash::param_hash;

/// A model's role, derived from its launch command - never a hardcoded id-set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    Llm,
    Embed,
    Rerank,
    Stt,
    Image,
    /// A text-to-speech server (`POST /v1/audio/speech`).
    Tts,
    /// A decision server, Gufo's `serve decision` (`POST /v1/systemone`).
    Decision,
    /// A fronted service with a placeholder `cmd` (e.g. a TTS proxy) - no GPU of
    /// its own; excluded from the measure worklist, footprint hand-set.
    TtsProxy,
}

impl ModelType {
    /// Parse the spelling [`ModelType::as_str`] produces, which is also what an
    /// operator writes in `[types]`. `None` for anything else, so a typo is rejected
    /// rather than silently classified.
    pub fn from_name(name: &str) -> Option<ModelType> {
        Some(match name {
            "llm" => ModelType::Llm,
            "embed" => ModelType::Embed,
            "rerank" => ModelType::Rerank,
            "stt" => ModelType::Stt,
            "image" => ModelType::Image,
            "tts" => ModelType::Tts,
            "decision" => ModelType::Decision,
            "tts-proxy" => ModelType::TtsProxy,
            _ => return None,
        })
    }

    /// Every spelling `from_str` accepts, for error messages and validation.
    pub const NAMES: &'static [&'static str] =
        &["llm", "embed", "rerank", "stt", "image", "tts", "decision", "tts-proxy"];

    pub fn as_str(self) -> &'static str {
        match self {
            ModelType::Llm => "llm",
            ModelType::Embed => "embed",
            ModelType::Rerank => "rerank",
            ModelType::Stt => "stt",
            ModelType::Image => "image",
            ModelType::Tts => "tts",
            ModelType::Decision => "decision",
            ModelType::TtsProxy => "tts-proxy",
        }
    }
}

/// The task of a Gufo command, `gufo serve <task>`: `Some("llm")` for a bare
/// `gufo serve` or one whose next token is a flag, `None` for a command that is not
/// Gufo's. Gufo is recognised by its binary as the first word, by name or by path.
pub fn gufo_task(cmd: &str) -> Option<&str> {
    let mut tokens = cmd.split_whitespace();
    let binary = tokens.next()?;
    if binary.rsplit('/').next() != Some("gufo") || tokens.next() != Some("serve") {
        return None;
    }
    match tokens.next() {
        Some(task) if !task.starts_with('-') => Some(task),
        _ => Some("llm"),
    }
}

/// Does the weights-on-disk floor apply to this command? Not to a Gufo task server
/// (`asr`, `tts`, `embedding`, `rerank`, `decision`): those load parts of what their
/// command names off the GPU or on demand, so their footprint sits well below the
/// files and the floor reports a correct reading as under-measured. Measured: a
/// decision server at 23.2 GB against 31.6 GB of named weights, matching what Gufo
/// itself reports on the device.
pub fn weight_floor_applies(cmd: &str) -> bool {
    gufo_task(cmd).is_none_or(|task| task == "llm")
}

/// Classify a model by the binary / flags in its command.
pub fn type_from_cmd(cmd: &str) -> ModelType {
    if let Some(task) = gufo_task(cmd) {
        return match task {
            "asr" => ModelType::Stt,
            "embedding" => ModelType::Embed,
            "rerank" => ModelType::Rerank,
            "tts" => ModelType::Tts,
            "decision" => ModelType::Decision,
            _ => ModelType::Llm,
        };
    }
    if cmd.contains("sd-server") {
        ModelType::Image
    } else if cmd.contains("whisper-server") {
        ModelType::Stt
    } else if cmd.contains("--reranking") {
        ModelType::Rerank
    } else if cmd.contains("--embedding") {
        ModelType::Embed
    } else {
        ModelType::Llm
    }
}

/// The model's own weight file (as it appears in the command - an in-container
/// path until the `[paths]` map resolves it), for existence/prune checks. Flags
/// are tried in priority order so a diffusion model wins over a stray `-m`.
pub fn primary_file(cmd: &str) -> Option<String> {
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    for flag in ["--diffusion-model", "-m", "--model", "--llm"] {
        for (index, token) in tokens.iter().enumerate() {
            if *token == flag {
                if let Some(value) = tokens.get(index + 1) {
                    return Some((*value).to_string());
                }
            }
        }
    }
    None
}

/// Extensions that name a weight file a backend loads into memory.
///
/// Used to total a model's weights on disk, which is a floor on the footprint of a
/// fully offloaded model (see `crate::weights`). Deliberately extension-driven
/// rather than a flag allowlist: one command names its weights across many flags (`-m`,
/// `--diffusion-model`, `--vae`, `--t5xxl`, `--llm`, `--mmproj`, ...) and the next
/// backend invents more, so an allowlist silently misses one while the extension
/// keeps holding.
const WEIGHT_EXTENSIONS: &[&str] = &[".gguf", ".safetensors", ".bin", ".ckpt", ".pt", ".pth"];

/// Every weight file the command names, in order, deduplicated.
///
/// What the command *names*, which is not everything it *loads*: a split GGUF names
/// one shard and loads the chain. `crate::weights` resolves that and decides what a
/// token that merely looks like a path is worth, so collection here stays loose.
pub fn weight_files(cmd: &str) -> Vec<String> {
    let mut files: Vec<String> = Vec::new();
    for token in cmd.split_whitespace() {
        let lowered = token.to_ascii_lowercase();
        if WEIGHT_EXTENSIONS.iter().any(|extension| lowered.ends_with(extension))
            && !files.iter().any(|seen| seen == token)
        {
            files.push(token.to_string());
        }
    }
    files
}

/// Gufo's `--cache-ram-bytes 0` means "auto": half of free host RAM, at most 32 GiB.
/// The cap is what can be held, so that is what is assumed.
const GUFO_AUTO_CACHE_BYTES: f64 = 32.0 * 1024.0 * 1024.0 * 1024.0;

/// The host-side prompt cache a server's command implies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HostCache {
    /// Does the server hold one at all, stated or not?
    pub holds: bool,
    /// Its size in GB where the command states it. `None` when it holds one of an
    /// unstated size, and the caller assumes `host_cache_gb`.
    pub declared_gb: Option<f64>,
    /// The flag that sizes it, for a suggestion that names a value to set.
    pub flag: &'static str,
}

/// The host prompt cache a server holds, per its command and type.
///
/// A llama.cpp server (`llm`, `embed`, `rerank`) holds one capped by `-cram` /
/// `--cache-ram`, in MiB; `-cram 0` disables it, and an absent flag is not zero:
/// recent builds default to 8192 MiB without the flag appearing anywhere. The memory
/// is anonymous and private-dirty, so the kernel cannot reclaim it, and llama.cpp
/// evicts only against the cap, never against host pressure.
///
/// A Gufo LLM (`gufo serve llm`) holds one sized by `--cache-ram-bytes`, in bytes:
/// `off` disables it and `0` is Gufo's automatic size, assumed at its 32 GiB cap.
/// Gufo's task servers hold none, whatever their type.
pub fn host_cache(cmd: &str, model_type: ModelType) -> HostCache {
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    let value_of = |flags: &[&str]| {
        tokens
            .iter()
            .position(|token| flags.contains(token))
            .and_then(|index| tokens.get(index + 1).copied())
    };
    if let Some(task) = gufo_task(cmd) {
        let holds = task == "llm";
        let declared_gb = if holds {
            value_of(&["--cache-ram-bytes"]).and_then(|value| match value {
                "off" => Some(0.0),
                _ => value.parse::<f64>().ok().map(|bytes| {
                    let bytes = if bytes == 0.0 { GUFO_AUTO_CACHE_BYTES } else { bytes };
                    bytes / crate::platform::BYTES_PER_GIB
                }),
            })
        } else {
            Some(0.0)
        };
        return HostCache { holds, declared_gb, flag: "--cache-ram-bytes" };
    }
    let holds = matches!(model_type, ModelType::Llm | ModelType::Embed | ModelType::Rerank);
    let declared_gb = value_of(&["-cram", "--cache-ram"])
        .and_then(|value| value.parse::<f64>().ok())
        .map(|mib| mib * 1024.0 * 1024.0 / crate::platform::BYTES_PER_GIB);
    HostCache { holds, declared_gb, flag: "-cram" }
}

/// Does this command look like a placeholder proxy rather than a real server
/// (e.g. `sleep infinity`)? Such entries allocate no GPU and are excluded from
/// the measure worklist.
pub fn looks_like_proxy(cmd: &str) -> bool {
    if gufo_task(cmd).is_some() {
        // A Gufo LLM may name no weight file at all (it resolves pinned weights).
        return false;
    }
    let first = cmd.split_whitespace().next().unwrap_or("");
    first == "sleep" || (primary_file(cmd).is_none() && !cmd.contains("-server"))
}

/// A parsed, classified model ready for measurement or matrix math.
#[derive(Debug, Clone)]
pub struct ModelRecord {
    pub id: String,
    /// The launch command, macro-expanded and normalized to one line.
    pub cmd: String,
    pub model_type: ModelType,
    /// Weight path as written in the command (container path until mapped).
    pub primary_file: Option<String>,
    pub param_hash: String,
}

impl ModelRecord {
    /// Build a record from an id and an already-expanded, normalized command.
    pub fn from_expanded(id: impl Into<String>, cmd: impl Into<String>) -> Self {
        let id = id.into();
        let cmd = cmd.into();
        let mut model_type = type_from_cmd(&cmd);
        if model_type == ModelType::Llm && looks_like_proxy(&cmd) {
            model_type = ModelType::TtsProxy;
        }
        let primary_file = primary_file(&cmd);
        let param_hash = param_hash(&cmd);
        ModelRecord {
            id,
            cmd,
            model_type,
            primary_file,
            param_hash,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_derivation() {
        assert_eq!(
            type_from_cmd("/opt/sdcpp/bin/sd-server --diffusion-model /x.gguf"),
            ModelType::Image
        );
        assert_eq!(
            type_from_cmd("/opt/whisper/bin/whisper-server -m /x.bin"),
            ModelType::Stt
        );
        assert_eq!(
            type_from_cmd("/app/llama-server -m /x.gguf --reranking --pooling rank --embedding"),
            ModelType::Rerank
        );
        assert_eq!(
            type_from_cmd("/app/llama-server -m /x.gguf --embedding --pooling last"),
            ModelType::Embed
        );
        assert_eq!(type_from_cmd("/app/llama-server -m /x.gguf -c 4096"), ModelType::Llm);
    }

    #[test]
    fn primary_file_priority() {
        assert_eq!(
            primary_file("/opt/sdcpp/bin/sd-server --diffusion-model /sd/u.gguf --vae /sd/vae"),
            Some("/sd/u.gguf".to_string())
        );
        assert_eq!(
            primary_file("/app/llama-server -m /models/a.gguf -ngl 99"),
            Some("/models/a.gguf".to_string())
        );
        assert_eq!(primary_file("/app/llama-server -ngl 99"), None);
    }

    #[test]
    fn weight_files_collects_every_named_file() {
        // A diffusion command names its weights across four different flags; the
        // footprint floor needs all of them, not just the primary file.
        let sd = "/opt/sdcpp/bin/sd-server --diffusion-model /sd/unet/z.Q6_K.gguf \
                  --llm /sd/text_encoders/qwen3.Q4_K_M.gguf --vae /sd/vae/ae.safetensors \
                  --diffusion-fa --vae-tiling --steps 8";
        assert_eq!(
            weight_files(sd),
            vec![
                "/sd/unet/z.Q6_K.gguf".to_string(),
                "/sd/text_encoders/qwen3.Q4_K_M.gguf".to_string(),
                "/sd/vae/ae.safetensors".to_string(),
            ]
        );
        // whisper's `.bin`, and a repeated path counted once.
        assert_eq!(
            weight_files("/opt/whisper/bin/whisper-server -m /m/ggml.bin --model /m/ggml.bin"),
            vec!["/m/ggml.bin".to_string()]
        );
        // Non-weight tokens (an output path, a template) are not weights.
        assert!(weight_files("/app/llama-server -ngl 99 -o /tmp/out.png").is_empty());
    }

    /// `-cram` is in MiB and caps host RAM, not VRAM. An absent flag is not zero:
    /// recent llama.cpp takes 8192 MiB without the flag appearing anywhere, so the
    /// caller has to decide what to assume rather than read a 0 here.
    #[test]
    fn cache_ram_is_read_in_mib_and_absence_is_not_zero() {
        assert_eq!(
            host_cache("/app/llama-server -m /m.gguf -cram 4096", ModelType::Llm).declared_gb,
            Some(4.0)
        );
        assert_eq!(
            host_cache("/app/llama-server -m /m.gguf --cache-ram 8192 -c 4096", ModelType::Llm).declared_gb,
            Some(8.0)
        );
        // Explicitly disabled is a real, declared zero.
        assert_eq!(host_cache("/app/llama-server -m /m.gguf -cram 0", ModelType::Llm).declared_gb, Some(0.0));
        // Unstated, and a flag with nothing after it.
        assert_eq!(host_cache("/app/llama-server -m /m.gguf -c 4096", ModelType::Llm).declared_gb, None);
        assert_eq!(host_cache("/app/llama-server -m /m.gguf -cram", ModelType::Llm).declared_gb, None);
    }

    #[test]
    fn proxy_detection() {
        let r = ModelRecord::from_expanded("tts-1", "sleep infinity");
        assert_eq!(r.model_type, ModelType::TtsProxy);
        assert_eq!(r.primary_file, None);
    }

    /// Gufo serves every task from one binary, so the type comes from the word after
    /// `serve`, not from llama.cpp's flags or binary names. Shapes as deployed.
    #[test]
    fn a_gufo_command_is_typed_by_its_task() {
        let cases = [
            ("gufo serve llm -i 127.0.0.1 -p 9029 -m /models/n.gguf -c 524288", ModelType::Llm),
            ("gufo serve -m /models/n.gguf", ModelType::Llm),
            ("gufo serve asr -i 127.0.0.1 -p 9030 -m /models/Qwen3-ASR-1.7B -c 1024", ModelType::Stt),
            ("gufo serve embedding -m /models/emb", ModelType::Embed),
            ("gufo serve rerank -m /models/rr", ModelType::Rerank),
            ("gufo serve tts -i 127.0.0.1 -p 9031 -m /models/Qwen3-TTS -c 8192", ModelType::Tts),
            ("gufo serve decision -m /models/Clef-2/Clef-2-Q4_K_M.gguf -c 16384", ModelType::Decision),
            ("/usr/bin/gufo serve tts -m /models/t", ModelType::Tts),
        ];
        for (cmd, expected) in cases {
            assert_eq!(ModelRecord::from_expanded("m", cmd).model_type, expected, "{cmd}");
        }
        assert_eq!(gufo_task("/app/llama-server -m /m.gguf"), None);
        assert_eq!(gufo_task("gufo bench -m /m.gguf"), None);
    }

    /// A Gufo LLM may name no weight file (it resolves pinned weights), which made the
    /// proxy heuristic, "no weights and no `-server`", call it a proxy.
    #[test]
    fn a_gufo_llm_naming_no_weights_is_not_a_proxy() {
        let record = ModelRecord::from_expanded("q", "gufo serve llm -i 127.0.0.1 -p 9026 -c 1048576");
        assert_eq!(record.model_type, ModelType::Llm);
    }

    /// Gufo sizes its prompt cache in bytes under its own flag, and its task servers
    /// hold none. Reading neither assumed `host_cache_gb` for all of them.
    #[test]
    fn a_gufo_prompt_cache_is_read_from_cache_ram_bytes() {
        let llm = |flags: &str| host_cache(&format!("gufo serve llm -m /m.gguf {flags}"), ModelType::Llm);
        assert_eq!(llm("--cache-ram-bytes 2684354560").declared_gb, Some(2.5));
        assert_eq!(llm("--cache-ram-bytes off").declared_gb, Some(0.0));
        assert_eq!(llm("--cache-ram-bytes 0").declared_gb, Some(32.0), "auto is assumed at its cap");
        assert_eq!(llm("-c 4096").declared_gb, None, "unstated");
        assert!(llm("").holds);
        assert_eq!(llm("").flag, "--cache-ram-bytes");
        // `-cram` is llama.cpp's flag; Gufo's is the one that counts.
        assert_eq!(llm("-cram 4096").declared_gb, None);
        for task in ["asr", "tts", "embedding", "rerank", "decision"] {
            let cache = host_cache(&format!("gufo serve {task} -m /m"), ModelType::Embed);
            assert!(!cache.holds, "{task}");
            assert_eq!(cache.declared_gb, Some(0.0), "{task}");
        }
        assert_eq!(host_cache("/app/llama-server -m /m.gguf", ModelType::Embed).flag, "-cram");
    }
}
