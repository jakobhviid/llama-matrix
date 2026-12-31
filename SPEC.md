# SPEC.md - schemas & contracts of record

The authoritative definitions. When this file and the code disagree, the **code
wins and this doc is the bug** - fix the doc (Principle #10). Covers: the
`llama-matrix.toml` policy schema, the per-model measurement-store schema, the
llama-swap config parsing contract, the param-hash, model-type derivation, load
triggers, and the matrix DSL. Compiled into `--llm`.

---

## 1. `llama-matrix.toml` - policy

llama-matrix's own config, separate from llama-swap's `config.yaml`. All keys are
optional; omission takes the documented default. Scalars are managed by
`llama-matrix configure`; structured tables are hand-edited.

```toml
# ---- scalars (managed by `llama-matrix configure set …`) ----
config      = "config.yaml"              # path to the llama-swap config.yaml
endpoint    = "http://localhost:8080"  # llama-swap base URL
budget      = 50.0                       # GB llama-matrix may plan against.
                                         #   Omit → auto-detect the physical total.
margin      = 4.0                        # GB safety slack inside the budget.
host_budget = 31.7                       # GB of HOST RAM to plan against (§7.4).
                                         #   Omit → the total `measure` detected.
host_margin = 4.0                        # GB safety slack inside the host budget.
host_cache_gb = 8.0                      # GB of host prompt cache to assume per
                                         #   llama-server when `-cram` is unstated.
on_host_overflow = "warn"                # warn | exclude | error  (host-RAM overflow, §7.4)
max_models_per_set        = 5            # cap on models resident at once, any set (§1.4)
max_cache_holders_per_set = 3            # cap on llama.cpp servers per set (§1.4)
on_overflow = "group"                    # group | error  (over-cap / too-many-combos handling)
on_unconfirmed  = "warn"                 # warn | exclude | error  (unconfirmed footprints, §7.2)
probe_image_size = "1024x1024"           # WxH the image load-trigger generates at (§7)

# ---- structured tables (hand-edited) ----

[paths]                    # container → host weight-dir mapping. Omit if native.
"/models"    = "/srv/llama/models"
"/sd-models" = "/srv/llama/sd-models"

[roles]                    # override the type-derived role assignment.
# A NON-EMPTY list REPLACES the derivation for that role -- it is the COMPLETE set,
# so a type-derived model not named here is demoted to an ordinary unit. Omit or
# leave empty to derive from model type. Why it is authoritative: ARCHITECTURE §4.2.
aux    = ["embed-id", "rerank-id", "whisper-id", "tts-id"]
images = ["image-a", "image-b"]

[types]                    # per-id model-type override; see §6.
# Type is derived from the launch command and decides the LOAD TRIGGER, so a backend
# the derivation does not recognise falls back to `llm`, gets sent a chat completion,
# and fails to load. Name it here instead. One of: llm, embed, rerank, stt, image,
# tts, decision, tts-proxy. An unrecognised value is an error, not a no-op.
"my-sd-fork" = "image"

[groups]                   # DISTINCT model ids collapsed into one mutually exclusive unit.
# Emitted as `(a | b | c)` and sized by the largest member, so the set reserves room
# for whichever one loads. Applies to ANY model type, images included, and applies
# whenever declared: there is no switch to turn it on.
gemma  = ["gemma-27b-q4", "gemma-27b-q4-nothink", "gemma-27b-abliterated-q5"]
images = ["flux", "chroma", "z-image"]   # one diffusion server at a time

[evict_costs]              # which model the solver keeps under pressure (§1.3).
# Per-TYPE tiers, ordered by what it costs to get the model serving again; higher =
# costlier to evict = prefer to keep. All optional.
llm    = 20
image  = 5
rerank = 4
embed  = 3
stt    = 2
tts    = 2
decision = 4
"tts-proxy" = 1
aux    = 3                 # shorthand: sets embed/rerank/stt/tts/tts-proxy at once

[evict_costs.models]       # per-model-id overrides, which win over the role tier.
"qwen3-coder-30b" = 40
```

### 1.1 Scalar semantics

| key | type | default | notes |
|---|---|---|---|
| `config` | string (path) | `config.yaml` | the llama-swap config.yaml (relative to the working dir); written by `setup`, overridable per-run with `--config` |
| `endpoint` | string (URL) | `http://localhost:8080` | llama-swap address; also `--endpoint` per run |
| `budget` | float (GB) | *auto-detected total* | hard cap; resolution: `--budget` > this > detected total > **error** |
| `margin` | float (GB) | `4.0` | `ceiling = budget − margin` |
| `host_budget` | float (GB) | *the host total `measure` recorded* | the **host RAM** side of the fit (§7.4). A pack that fits the GPU can still exhaust the box |
| `host_margin` | float (GB) | `4.0` | `host_ceiling = host_budget − host_margin` |
| `host_cache_gb` | float (GB) | `8.0` | host prompt cache to assume per llama-server whose command does not state `-cram`. llama.cpp's own default is 8192 MiB **per process** and is taken whether or not the flag appears; a command that states `-cram` uses its own value, and a build with no such cache takes `0`. The one assumed term in the host arithmetic (§7.4) |
| `on_host_overflow` | enum | `warn` | what `build` does with a set that costs more host RAM than the host ceiling. `warn` = emit it and name it with the arithmetic; `exclude` = leave it out (a safe under-declaration); `error` = refuse. `warn` is the default because one term of the sum is a declared cap rather than a measurement |
| `max_models_per_set` | integer | *no cap* | at most this many models resident at once in any declared set (§1.4). Proxy entries do not count; an alternation counts once |
| `max_cache_holders_per_set` | integer | *no cap* | as above, but counting only llama.cpp servers, which are what hold a host prompt cache (§7.4) |
| `on_overflow` | enum | `group` | applies to **both** the 1000-combination cap and an intractably large maximal-pack enumeration. `group` = drop the over-cap set / keep the bounded packs + warn (a safe under-declaration); `error` = refuse |
| `on_unconfirmed` | enum | `warn` | what `build` does with a footprint whose allocation was never confirmed (§7.2, and every entry written before that was recorded). `warn` = plan with it, but name it *and* the declared sets that depend on it; `exclude` = leave the model out of the matrix (a safe under-declaration); `error` = refuse to build |
| `probe_image_size` | string `WxH` | `1024x1024` | resolution the image load-trigger generates at. A diffusion model's allocation scales with it, so this decides what an image footprint **means** - probe at the size you actually serve, since a footprint measured at 256x256 is only a floor for anything larger |

### 1.2 The `configure` surface

`configure` manages **only scalars** (§1.1), via a single `SETTINGS` source of
truth (dotted key ↔ TOML path, value domain, description, default):

```
llama-matrix configure list            # every scalar + its effective value
llama-matrix configure keys            # settable keys (feeds shell completion)
llama-matrix configure get budget
llama-matrix configure set budget 50   # validates, writes comment-preserving
llama-matrix configure unset budget    # revert to default (auto-detect)
```

Values accept friendly forms (enums case-insensitive; floats plain). Writes use a
comment-preserving TOML editor, so hand-written comments and the `[paths]`/`[roles]`/
`[groups]`/`[types]`/`[evict_costs]` tables survive. Structured tables are **not** settable here;
edit them directly.

### 1.3 `[evict_costs]`: which model the solver keeps

llama-swap answers a request by picking the declared set that minimizes the summed
cost of the running models it would have to evict (§3), so a cost is a **keep**
weight: higher = costlier to evict = prefer to keep. Positive integers only.

Every model in the matrix is emitted with a cost, resolved in this order:

1. a `[evict_costs.models]` entry for that exact model id;
2. the tier for its **model type** (§6);
3. the `aux` shorthand, which sets the five service tiers at once (`embed`, `rerank`,
   `stt`, `tts`, `tts-proxy`);
4. the built-in for that type.

| type | built-in | reload on the reference box |
|---|---|---|
| `tts-proxy` | `1` | instant: it fronts a service that is already running |
| `stt` | `2` | ~2 s |
| `tts` | `2` | a few seconds |
| `embed` | `3` | ~2 s |
| `rerank` | `4` | ~8 s |
| `decision` | `4` | ~5 s; a small LLM serving one fixed task |
| `image` | `5` | reads as ~2 s to `ready`, but see below |
| `llm` | `max(20, Σ image costs + 1)` | 10 s to 100 s |

**The tier follows what a model IS, not which pool it rides in.** These used to be the
same thing, keyed on the `[roles]` split, so a `[roles]` list that demoted an embedding
model out of `aux` also promoted it into the *llm* tier: a two-second reload priced
like a hundred-second one, purely because of where it was not. What a model costs to
reload is a property of the model.

**Why `image` sits above the service tiers despite reading as 2 s.** `load_s` measures
time to `ready`, and a diffusion server is ready long before it allocates (§7.2); the
first generation after a reload pays for it. The cheap reading is an artefact of where
the measurement stops, and the tier reflects the real cost rather than the number.

The `llm` tier scales with the image pool rather than resting on a constant, because
the guarantee wanted is "keeping a second conversational model beats keeping the
entire idle image pool" - which is a fact about the pool's size, not about any one
number. llama-swap minimises the **summed** cost of what it evicts, so "prefer one X
over N Ys" can only be written as `cost(X) > N x cost(Y)`; that is a property of the
solver's objective, not of the models.

The consequence is worth seeing plainly: the `llm` tier is partly a function of how
many image models the roster has. Five at tier 5 put it at 26, ten put it at 51. Pin
`llm` explicitly to stop that, and the build **warns if the pin no longer clears the
pool**, because below it the solver drops a conversational model to keep image servers
nothing has touched. A **heavy** is an llm and takes the llm tier: it occupies exactly one declared
set, so a tier of its own would change the solver's answer only when an image is
requested beside it, and there the llm tier is already the one that keeps it.

**What these tiers cannot express is recency.** A cost is static, so a model that has
not been touched in hours is priced exactly as it was when it was hot. Two same-tier
models that do not fit together will still alternate, and no ordering of the tiers
fixes that. See `ROADMAP.md`'s *evict_cost from recency*, which also records why
pricing by reload latency
*alone* would be worse than what is here.

Costs are keyed by **model id**, not by logical unit, so an override on one quant of a
collapsed model leaves its twins on the type tier. A `[evict_costs.models]` key naming
no model in the matrix is a warning (a typo, or a model that is unmeasured or excluded);
a `0` or a value above 1000000 is rejected when the policy is read.

Costs are a tie-break among sets that **already fit** - they never affect the fit
predicate or the knapsack.

---

### 1.4 Capping how many models a set may hold

Three things bound a declared set, and they are not interchangeable:

| bound | knob | unit |
|---|---|---|
| VRAM | `budget` − `margin` | gigabytes, always enforced |
| host RAM | `host_budget` − `host_margin` | gigabytes, enforced per `on_host_overflow` |
| **how many** | `max_models_per_set`, `max_cache_holders_per_set` | a count |

A count is the axis no quantity can express. Use it for what scales per *process*
rather than per gigabyte: llama-swap's own swap churn, file descriptors, scheduler
pressure, or simply a rule of thumb you want the matrix to respect.

**What counts as one.** Each `&`-joined member is one. An alternation `(a | b)` is
**one**, because llama-swap loads a single member: grouping models is therefore also
how you spend fewer slots. `+aux` expands and each aux member counts, because they
really are resident. A **proxy entry does not count at all** (§6): it fronts a service
llama-swap does not allocate for, so it is reserved overhead like `margin`, not a unit
the knapsack schedules.

**`max_cache_holders_per_set` is the sharper of the two.** A llama.cpp server holds a
host prompt cache (§7.4) and nothing else on a typical roster does, so an image, STT
or proxy entry costs a model slot but no cache slot. Where `host_budget` cannot help
because the store has no `d_host` yet, this bounds the same resource by counting
instead of measuring. Where it can, prefer `host_budget`: it is a measurement, and
this is a proxy for one.

**Choosing values.** Start from what the box has, not from a round number:

- `max_cache_holders_per_set` ≈ `(host RAM − host_baseline − headroom) / cache size`,
  where cache size is `-cram` if declared and `host_cache_gb` (8 GB) if not. On a
  31 GB box with a 6 GB baseline and 8 GB caches, that is two, maybe three.
- `max_models_per_set` is the blunt one: pick it from process-level limits or from
  what you are willing to have swap at once. Remember aux comes off the top.

**A cap and the affordable `-cram` interact, and the obvious test misleads.** A cap
does **not** move the *clean threshold* - the largest `-cram` at which no set is over.
It changes how many sets exceed it above that point. Measured on the reference box,
both caps clean at 2560 and both dirty at 3072, which reads as "the cap bought
nothing":

| cap | `-cram` | packs | excluded for host |
|---|---|---|---|
| 5 | 3072 | 284 | 10 |
| 6 | 3072 | 179 | 29 |

Under `on_host_overflow = "exclude"` that difference is the entire decision. Compare
the *grid*, not the boundary, and after setting a cap re-check what `-cram` it now
affords.

**The counter-intuitive part: a cap can make the block bigger.** Packs are maximal by
GB, so capping cardinality makes *every* combination of exactly the capped size
maximal. A 14-unit roster capped to three units per pack emits up to C(14,3) = 364
packs where it emitted 208 before, and capped to four, C(14,4) = 1001, past the
`MAX_PACKS` guard. The cap declares strictly *less* co-residency and strictly *more*
sets. Watch `on_overflow` if you set one low on a wide roster.

**How it is enforced, and why that matters.** The caps go into the knapsack, not into
a filter over the finished block. llama-swap treats any subset of a declared set as
valid, so dropping an over-cap six-member pack afterwards would take with it the
five-member combinations it licensed. Instead "maximal" means *no further unit fits,
in GB or in slots*. A final guard re-derives each emitted set's counts from its
expression and fails the build if one is over, which is an independent check of the
same claim rather than a restatement of it.

Both are unset by default, and unset costs nothing: the enumeration sees `usize::MAX`
and behaves exactly as it did before. A cap can only ever remove declarations, so it
cannot make a matrix less safe (Principle 1).

## 2. The measurement store - the measure↔build contract

Measurements live in a **`measurements/` directory** beside `llama-matrix.toml`,
**one JSON file per model** plus one reserved box-level file. Not a single blob:
per-model files are small, never hand-edited, retained indefinitely (even after a
model leaves the config), and cheap to keep - so old footprints stay cached and a
re-added model is an instant hit. The store is **per box** (footprints are a
property of `(model, box)`, so they must not travel with the weights).

```
<config-dir>/measurements/
  _box.json            # box-level values (no per-model home)
  <model-id>.json      # one per model; footprints stack here, keyed by param-hash
```

**`_box.json`:**

```json
{
  "baseline": 0.16,           // GB, empty pool occupancy: the LOWEST settled reading of the sweep (§7.3)
  "detected_total": 111.5,    // GB physical pool at sweep time (build may override via budget)
  "host_total": 31.7,         // GB host RAM on the box (§7.4); omitted where unreadable
  "host_baseline": 4.2,       // GB host RAM held with nothing loaded (§7.4)
  "date": "2026-01-01",       // last sweep
  "additivity_check": { "combo": ["a","b","c"], "predicted": 73.15, "measured": 73.15, "error": 0.0 }
                              // written by `validate` (§7.5); absent until it has run
}
```

**`<model-id>.json`** - multi-measurement per model, keyed by the param-hash (§4).
Carries the model's `type`, its primary weight `file`, and a `measurements` map,
one entry per distinct footprint it has been measured at:

```json
{
  "type": "llm",              // llm | embed | rerank | stt | image | tts | decision | tts-proxy
  "file": "/models/Coder-70B/Coder-70B-Q4_K_M.gguf",  // in-container path
  "measurements": {
    "b7e718dc3aac": {         // param-hash of the footprint-affecting flags
      "status": "ok",         // ok | FAILED
      "d_total": 49.05,       // GB delta over baseline - the primary number
      "load_total": 30.05,    // optional; GB held at load, where d_total is a ceiling above it
      "d_vram": 48.77, "d_gtt": 0.27,           // optional; omitted, never 0, when unknown
      "abs_total": 49.21, "abs_vram": 48.92, "abs_gtt": 0.29,
      "load_s": 42.0,         // seconds to ready → feeds evict_costs
      "allocation_confirmed": true,   // was the load-trigger seen to finish? (§7.2)
      "serving_verified": true,       // did /props confirm the served cmd? (§7.1)
      "peak_total": 49.60,    // highest delta seen while allocating (insight only)
      "weights_gb": 49.90,    // total weights the cmd loads, shard chains resolved
      "d_host": 1.10,         // GB host RAM the load added - a floor, see §7.4
      "pool_baseline": 0.16,  // empty-pool occupancy this delta was taken against (§7.3)
      "contended": false,     // was anything else in the pool during the window? (§7.3)
      "params": "…the hashed (memory) cmd, human-readable…",
      "measured_at": "2026-01-01"
    }
  }
}
```

The filename is the model id (a legible 1:1 with config entries), and lookup opens
that file directly. A **rename** therefore orphans a file, and `measure` recovers it:
on a miss it looks for the same param-hash under an id the config no longer names, and
adopts that footprint instead of re-loading. Sound for the same reason the cache is -
an equal hash is an equal memory command, so the same weights under the same
footprint-affecting flags - and bounded to ids the config has dropped, because
adopting from a **live** id would quietly stop measuring it (two ids sharing a hash,
such as a `-nothink` twin, are each loaded today, and those independent readings are
what makes a disagreement between them visible). Only a confirmed entry is adopted.

> **The per-pool fields are optional.** `d_vram`/`d_gtt`/`abs_vram`/`abs_gtt` are
> written only by a backend that can separate pools (AMD `amdgpu` sysfs, which reads
> `mem_info_vram_used` + `mem_info_gtt_used`). A single-pool or unified-memory
> backend (NVIDIA, Apple Silicon) **omits them entirely** rather than writing `0`, so
> a recorded `0` always means a measured zero and never "not measured". `build`
> consumes only `d_total` either way.
>
> Entries written before this distinction existed carry a literal `0` in all four.
> A nonzero total cannot hold zero in *both* pools, so that combination is
> recognised as unpopulated and cleared to "unknown" on read (a per-entry schema
> version does not exist; `_box.json`'s `written_by` is box-level).

> **`allocation_confirmed` is evidence, not decoration.** `status: "ok"` says a number
> was recorded; this says the number is **complete** - the load-trigger was seen to
> finish, and occupancy then stopped moving (§7.2). A footprint recorded without it may
> be a mid-load plateau, which under-counts the matrix, the one error direction that
> OOMs. `false` and *absent* carry the same weight (absent = the writer recorded no
> confirmation), so every entry in a store written without the field is unconfirmed
> until re-measured; `measure` treats such an entry as a cache **miss** and `build`
> applies `on_unconfirmed`. `serving_verified` is the §7.1 sibling and is informational: it is
> permanently unobtainable on some backends, so nothing gates on it.
>
> `peak_total` is the highest delta over baseline seen while the model was allocating,
> recorded because a diffusion step can transiently allocate above what it leaves
> resident. Nothing consumes it yet (`build` plans against `d_total`); it exists so
> peak budgeting has data to work from. On the reference box the gap is small and
> highly reproducible: across five diffusion models at `1024x1024` the peak sits
> 0.47-0.73 GB above the resident footprint (3-7%), matching to the hundredth of a GB
> across sweeps twenty days apart, well inside the default 4.0 GB `margin`. It scales
> with `probe_image_size`, as the footprint does. A llama.cpp model's peak equals its
> resident footprint. `weights_gb` totals the weights the command loads (§7.2), and is
> absent rather than partial when any of them could not be accounted for.

> **`load_total` is set where the load is not the ceiling.** A Gufo LLM (`gufo serve
> llm`) reserves a session-state pool when it loads and maps it only as sessions fill,
> so the occupancy read at load is short of what the model comes to hold with its
> sessions deep. For such a model `measure` reads the reserved pool once the model is
> `ready`, from the `gufo_shared_state_bytes` gauge in `/upstream/<id>/metrics`, else
> from `state_reserved_mib` in the last `event=load_completed` line llama-swap's
> `/logs/stream/upstream` buffer holds for the model's first `--served-model-name`. It
> records `d_total = load + pool` and keeps the load figure in `load_total`, so `build`
> plans against the ceiling and a re-measure records the ceiling again. Where neither
> source answers, `d_total` is the load figure and the entry is recorded unconfirmed
> (§7.2), with the reason, so `on_unconfirmed` decides rather than an optimistic number.

**Consumer rule (build):** for each model, compute its param-hash from the *current*
config, read `measurements/<id>.json`, and select `measurements[hash]`.

**A hash miss is a miss.** The param-hash covers every flag known to affect the
footprint, so an entry under a *different* hash was measured under different memory
flags and is not this model's footprint: reusing it would report a cache hit,
skip the re-measure, and plan the knapsack against a stale number (the exact
under-count §1 and §6 exist to prevent). The sole exception is a **hand-set proxy
entry**: a model typed `tts-proxy`, which is excluded from the measure worklist and
so is keyed by hand rather than by a config-derived hash (§6). Such an entry
resolves without a hash match, and only when it is the model's *only* `ok` entry.
The carve-out is on the model's **type**, never on "this model happens to have one
measurement".

Use `d_total` for fit math, `load_s` for eviction cost. `FAILED` entries carry no
footprint and are excluded (including at a matching hash). A model with no `ok`
measurement at the current hash is skipped with a warning: the build runs on
partial data; **missing is never treated as fits.**

**Retention & prune:** nothing is auto-deleted - a model removed from the config
keeps its file (re-adding hits the cache). A `FAILED` result likewise never overwrites
an existing `ok` footprint at the same hash: a bad load in one sweep (a rejected
trigger, a timeout during a `--force` re-measure) is no evidence against the stored
number, and clobbering it would silently drop the model from every future matrix. The
failure is reported in the sweep summary regardless. Pruning is **explicit only**
(`llama-matrix prune`), which may drop entries whose weight file is gone from disk.

**Migration:** a legacy single `measurements.json` (one blob, `models`/`baseline`/
`additivity_check` at top level) is read and split into the per-model layout on
first write; a legacy flat (one-measurement-per-model) entry is re-keyed under the
model's current param-hash. The reference tooling read both memory pools directly,
so **migrated entries usually carry a real VRAM/GTT split even where a
llama-matrix-written entry beside them has none**: a difference in provenance, not
in write path.

---

## 3. The matrix DSL (what `build` emits, what llama-swap consumes)

A `matrix:` block has three sub-keys:

- **`vars`** - short alias → model id, for readable expressions. A var name wins
  over an identical model id; if minted, keep aliases to **≤8 alphanumeric
  characters** (the schema-safe bound). Vars are optional as of llama-swap v243, and
  **llama-matrix currently emits none** - sets reference full model ids directly
  (valid on v243+). The `vars:` sub-key is reserved for a future readability pass.
- **`evict_costs`** - positive integers, default 1. Higher = costlier to evict =
  prefer to keep. llama-matrix emits one for **every** model in the matrix, so the
  block states what the solver will do rather than leaving it to be re-derived; the
  numbers come from `[evict_costs]` (§1.3).
- **`sets`** - named **DSL strings** (not lists).

**Operators:**

| op | meaning | expands |
|----|---------|---------|
| `&` | run together | `a & b` → `[a,b]` |
| `\|` | alternatives | `a \| b` → `[a]`, `[b]` |
| `()` | group | `(a\|b) & c` → `[a,c]`, `[b,c]` |
| `+ref` | inline another set | `+aux & x` |

`(a|b) & (c|d)` → `[a,c] [a,d] [b,c] [b,d]`. **Any subset of a declared set is a
valid co-resident group** - you need not load all of it; only the requested model
starts, and the set is the *maximal* group it may share space with.

**Solver on a request for X:** if X is running, forward; else among all declared
combinations containing X, pick the one minimizing the eviction cost of running
models not in it, evict the rest, start X.

**Constraints:** `matrix` XOR `groups` (mutually exclusive engines). **Expansion is
capped at 1000 combinations per expression** - the product of that expression's
`|`-group sizes.

### 3.1 Emitted set shapes

| set | form | meaning |
|---|---|---|
| `aux` | `embed & rerank & whisper` | ride-along pool (`&`) |

| `g_<name>` helper | `(q4 \| q6 \| q8)` | a logical model's quant alternatives (`\|`), referenced by `+g_<name>` - emitted **only** for a model with more than one variant |
| `images` | `img1 & img2 & +aux` | all image models co-resident (`&`), any subset valid |
| `pack<N>`, `pack<N>_<k>` | `single-a & +g_multi-b & img1 & +aux` | a maximal fitting combination of logical models, plus one maximal choice of the images that fit in what they leave; `_<k>` numbers the further choices |
| `llmimg_<id>`, `llmimg_<id>_<k>` | `+g_a & img1 & (img2 \| img3) & +aux` | one logical model + one maximal fitting image choice |
| `heavy_<id>`, `heavy_<id>_<k>` | `(q4 \| q6) & img1 & +aux` | a heavy unit alone + one maximal choice of the images that still fit |

**Reference rules:** a logical model with a single variant is referenced by its
**bare id** (`chat-a`); one with multiple variants gets a `g_<name>` helper set
(the `(a | b | …)` alternation) and is referenced by `+g_<name>`. `aux` is
referenced by `+aux` (omitted entirely when there are no aux models). Quant slots
and mutually-exclusive units → `|`; co-resident pools (images, multi-unit packs) →
`&`. Every emitted set satisfies `baseline + Σ(members at max quant) + aux_cost ≤
ceiling` (Architecture §4.6) or the build fails. A set whose expression duplicates one
already emitted is dropped, unless another set references it by `+name`. (llama-matrix emits no `vars:`, see §3
above; the `<name>` here are the model ids themselves.)

### 3.2 The generated marker

The block begins with a fixed marker comment line. `apply` anchors its splice on
that marker, so regeneration replaces the previous block cleanly (no duplicated
headers) and the very first cutover from `groups:` uses the same code path.

---

## 4. The param-hash

```
memory_cmd(cmd):
    drop each flag in STRIP_WITH_VALUE together with its following token
    drop each bare flag in STRIP_BARE
    keep everything else, in order
param_hash(cmd) := hash(memory_cmd(cmd))   # short hex key
```

`STRIP_WITH_VALUE` and `STRIP_BARE` are a **conservative allowlist of flags known
not to affect the footprint** (host/port/listen address, inference path, reasoning
toggle, chat-template file, cache-reuse, image sampler knobs like steps/cfg/guidance/
cache-mode, and the bare `--jinja`). Anything not on the list stays in the hash.
The risk direction is fixed by design: a stripped flag that *did* matter would be a
bug, so the list is short and audited; an unlisted flag that *doesn't* matter costs
only a harmless extra measure (Principle #6). **When adding a flag to the strip
list: if unsure whether it affects memory, don't.**

Examples of intended behavior: a `-nothink` twin (reasoning stripped) hashes equal
to its base. The same weights at `-np 2 -c 262144` vs `-np 6 -c 1572864` hash
differently, giving two measurements under one model id.

**Two ids sharing a hash are still measured separately.** The store is one file per
model **id** and the hash keys entries *within* a file (§2), so a second id that
hashes equal has no file of its own, misses, and is loaded like any other model. A
shared hash saves nothing on the sweep; what it saves is a second *distinct* footprint
to keep track of, and it buys a cross-check for free: seven twin pairs on the reference
box are each recorded under both ids, from separate loads, agreeing to within 0.02 GB.
A pair that disagrees is evidence about the box, not about the flag.

**The strip list is not symmetric between related flags, and cannot be.** `--reasoning`
is stripped; `--reasoning-budget` is not, because it was never audited, and an
unaudited flag stays in the hash. So adding a budget to one member of a hash-sharing
pair splits it and costs one measurement, with the emitted diff as the only notice.
That is the rule working, not failing - but it is not discoverable before the fact, so
**after changing a flag on one member of such a pair, diff the emitted block**; if the
unit count moved, the pair split. When a newly-split hash disagrees with its sibling,
suspect the measurement before crediting the flag (`measure` reports a re-measure that
disagrees with the stored value, §7.3). On the reference box the split came back
*identical* at 32.16 GB both ways, which is the evidence that `--reasoning-budget` is
footprint-neutral; it stays in the hash anyway, because one extra measurement is the
price of the rule that keeps the cache safe.

---

## 5. llama-swap config parsing contract

llama-matrix reads a standard llama-swap `config.yaml`:

- **Macro expansion - do this FIRST, before anything below.** llama-swap configs
  may define a global `macros:` map and reference `${macro}` inside `cmd` strings,
  plus the reserved substitutions `${PORT}`, `${PID}`, `${MODEL_ID}`, and
  `${env.VAR}` (multi-pass expansion). Every downstream step (binary/type
  detection, primary-file existence check, param-hash) operates on the **expanded**
  command - hashing or stat-ing an unexpanded `${…}` placeholder is a bug. A
  macro-free config expands to itself, so this is always safe to run.
- **Worklist** = the `models:` map keys, minus (a) hand-set proxy entries and
  (b) **selectors / virtual model ids** (llama-swap's per-request routing entries
  with strategies like `warm`/`pin`/`spillover`) - those are not loadable servers,
  so `measure` must skip them. The set of ids to measure *is* the config - never a
  parallel hand-kept list.
- **`cmd`** - the launch command scalar (folded `>` or literal `|`), normalized to
  one line, then macro-expanded. First token is the binary.
- **type** - derived from `cmd` (§6), never a hardcoded id-set.
- **primary file** - the first match of `--diffusion-model`, `-m`, `--model`,
  `--llm`.
- **path mapping** - a container path is resolved to a host path via `[paths]`;
  unmapped paths pass through unchanged (native deployments).
- **Unknown keys are tolerated.** llama-swap has many model-level keys llama-matrix
  doesn't consume (`cmdStop`, `unloadTimeout`, `concurrencyLimit`, `capabilities`,
  `filters`, `metadata`, `name`, `description`, …). The parser must ignore
  unrecognized fields, never fail closed on them - and the marker-anchored splice
  preserves every non-matrix key untouched.

## 6. Model-type derivation (from `cmd`)

| detected in `cmd` | type |
|---|---|
| `gufo serve <task>`: `asr` / `embedding` / `rerank` / `tts` / `decision`, and `llm` or no task | `stt` / `embed` / `rerank` / `tts` / `decision`, and `llm` |
| an image/diffusion server binary (e.g. `sd-server`) | `image` |
| a whisper server binary (e.g. `whisper-server`) | `stt` |
| `--reranking` | `rerank` |
| `--embedding` | `embed` |
| otherwise | `llm` |

Hand-set proxy entries (e.g. a fronted TTS service with a placeholder `cmd`) are
typed `tts-proxy` and excluded from the measure worklist; their footprint is set in
their `measurements/<id>.json` by hand (often ~0 GPU).

Gufo serves every task from one binary, so its commands are typed by the word after
`serve`, ahead of every other rule. The binary has to be the command's first word, by
name or by path. A Gufo command is never a proxy entry, though a Gufo LLM may name no
weight file (it can resolve pinned weights).

**`[types]` overrides the derivation, per id** (§1). The derivation reads the binary
and flags, which covers llama.cpp, stable-diffusion.cpp, whisper.cpp and Gufo and falls back
to `llm` for anything else. That fallback is not harmless: type picks the **load
trigger** (§7), so an unrecognised image backend is sent a chat completion, fails to
load, and is excluded from the matrix with a reason that points at the wrong thing.
The override is a *declaration about a backend*, not a measurement, which is why it is
hand-edited and why an unrecognised value is rejected rather than ignored - a silently
inert override would leave exactly the failure it was written to fix.

## 7. Load triggers (how `measure` forces a load)

Fire the request on its own thread (the load has to be **in flight** while `/running`
is polled for `ready`), then **wait for it to finish before sampling** - see §7.2 for
why awaiting it is load-bearing rather than tidy.

| type | endpoint | minimal body |
|---|---|---|
| llm | `POST /v1/chat/completions` | `{"model":M,"messages":[{"role":"user","content":"hi"}],"max_tokens":1}` |
| embed | `POST /v1/embeddings` | `{"model":M,"input":"x"}` |
| rerank | `POST /v1/rerank` | `{"model":M,"query":"x","documents":["a","b"]}` |
| stt | `POST /v1/audio/transcriptions` (multipart) | `model=M`, `file=@<tiny.wav>` |
| image | `POST /v1/images/generations` | `{"model":M,"prompt":"a cube","size":<probe_image_size>}` |
| tts | `POST /v1/audio/speech` | `{"model":M,"input":"hello","voice":V}` |
| decision | `POST /upstream/M/v1/systemone` | `{"model":M,"state":{"x":"y"},"questions":{"q":{"type":"noul","instructions":"Is x equal to y?"}}}` |

`V` is the first id `GET /upstream/M/v1/audio/voices` lists: a fixed-speaker model
refuses a request without one. A server with no such route gets no `voice` and takes
its default. llama-swap has no top-level route for a decision server, hence
`/upstream/`.

The image body's `size` comes from `probe_image_size` (§1.1, default `1024x1024`), not
a fixed token resolution: what a diffusion backend allocates scales with the
resolution, so the probe size is what an image footprint is a measurement *of*.

Adding a new type = add a row here (endpoint + minimal body) and, if it lives on a
different service/port, point the trigger there. The measurement math is
type-agnostic; only the load trigger differs.

### 7.1 Serving cross-check (the loaded cmd must be the hashed cmd)

`measure` derives the param-hash and `params` from the config **file**, but the load
runs through llama-swap, which serves whatever config **it** last hot-reloaded. When
those disagree (the file was edited underneath it, the reload hasn't landed, or
`--config` points at a copy), the footprint would be filed under the new hash while
describing a command that never ran: wrong data that never self-corrects, because
the hash then looks present.

Two sources answer this, strongest first.

**`GET /running` reports the command llama-swap launched** (v251+). That settles the
question outright, and for *every* backend: an image or STT server has no `/props`,
but llama-swap knows what it started. The comparison runs on the **memory command**
(the param-hash's token set, §3), so the port llama-swap assigns and the
footprint-neutral flags never raise a false mismatch, while any flag the hash is
built from does. A side still carrying an unexpanded `${...}` is not compared:
llama-swap substitutes `${PORT}`/`${PID}` at launch and the config file never can.
A mismatch names the tokens that moved, not both whole commands.

**Otherwise the served command is inferred from the loaded server**, via
`GET /upstream/<id>/props`, which returns llama.cpp's
`default_generation_settings.n_ctx` and `total_slots`.

**`-c` is not always the same quantity**, which the comparison has to respect.
Measured on one llama-swap v247 against one llama.cpp build:

| config | reported `n_ctx` | `total_slots` |
|---|---|---|
| `-c 262144 -np 2` | `131072` (`-c` divided by slots) | 2 |
| `-c 8192`, no `-np` | `8192` (`-c` itself) | 4 |

So the declared `-c` is accepted when it matches **either** the per-slot figure or
the reconstructed total (`n_ctx x total_slots`, allowing `slots - 1` tokens for the
integer division), and `total_slots` is compared **only** when the command states
`-np` (its default is neither 1 nor derivable from the command). That is still
decisive for the failure being guarded: any change to `-c` makes both readings wrong
at once.

- **Mismatch** → record nothing and report the model as failed with both numbers.
  Storing it is the one outcome that must not happen (§1 of `PRINCIPLES.md`).
- **Unconfirmable** → measure and record, but list the model in the summary's
  `unverified_serving`. That is where a llama-swap reporting no launched command
  lands when `/props` also has nothing to compare: an image or STT backend answers
  no `/props` at all, and a command saying `-c 0` (resolved from the model at load)
  offers nothing to compare against. Reported rather than passed off as verified
  (fail loud, never silent).

A model id missing from `GET /v1/models` is a **hint** only, used to explain a failed
load: an `unlisted` model is absent from that roster and still loadable (§8).

### 7.2 Allocation confirmation (`ready` is not `allocated`)

llama-swap reports a model `ready` when its upstream answers HTTP. For llama.cpp that
is after the allocation; for a **lazily-allocating backend it is not**. sd-server serves
immediately and allocates its weights and compute buffers when a generation actually
runs, so a footprint sampled at `ready` can be **under half** the truth, and is
non-deterministic (it captures whatever the loader happened to have allocated when
sampling started). Nothing about a plateau distinguishes it from a settled reading, so
no amount of stabilizing fixes this: the sampler cannot tell mid-load quiet from
post-load quiet.

The trigger's completion is the signal, because for such a backend **the trigger's work
is the allocation**:

1. Fire the trigger (§7), poll `/running` for `ready`, cross-check the served command
   (§7.1) - which `/running` itself carries, so it is read at the moment the model is
   ready rather than from a second request that could catch it being evicted.
2. **Await the trigger.** A 2xx means the work that allocates has finished. A non-2xx or
   a transport failure means the model may be half-loaded or already tearing down, so
   nothing is recorded beyond a `FAILED` entry naming the status. A Gufo server is the
   exception to the status half: it allocates when it loads, not during the request,
   so once llama-swap reports it `ready` any HTTP answer confirms the load, and only a
   request that got no answer is a failure. Overrunning the wait
   budget (900 s, measured from when the trigger was **fired**, so it never stacks on
   top of the 300 s ready timeout) records the reading with
   `allocation_confirmed: false`.
3. Only then stabilize (§8), requiring three consecutive quiet samples. Occupancy still
   moving when sampling stops is also `allocation_confirmed: false`.
4. Record `allocation_confirmed` with the measurement (§2), so the distinction survives
   into `build` instead of dying in the sweep log.

Two consequences that are part of the contract:

- **No request outlives its model.** The sweep waits for the trigger (or waits it out)
  before moving on, including after a failed load, so a request fired for one model can
  never still be allocating during the next model's baseline read or sampling window.
- **An unconfirmed entry is a cache miss.** `measure` re-measures it rather than
  reporting `cached`, so no operator has to know which entries to distrust. A store
  holding no confirmations re-measures in full; one holding them re-measures only what
  is suspect.

**The weights-on-disk floor.** A fully offloaded model cannot hold much less than its
weights, so `measure` totals the weights its command loads (`weights_gb`) and flags any
footprint below **0.90** of that total, in the sweep output and again in `build`'s
warnings. A **warning, never a verdict**: partial offload (`-ngl` below all layers,
`-ot`, `--cpu-moe`) is a legitimate reason to sit lower, and two verified image
measurements sat at 0.97-0.98, which is why the floor is not 1.0. It needs no GPU and no
cooperation from the backend, which is what makes it the cheapest cross-check available.

**What the command loads, not what it names.** A split GGUF is one model across several
files, and llama.cpp is handed the first and resolves the siblings itself, so the total
resolves the whole chain from the name it is given: `-%05d-of-%05d.gguf` stripped to a
stem and reformatted per index, which is llama.cpp's own naming contract, and the same
convention `.safetensors` shards use. This matters most where the floor is worth most.
The common split conventions emit a **metadata-only first shard holding no tensors**, so
a 77 GiB model's named file is a few MB, and a total over that file alone would be a
floor two orders of magnitude too low: it could not trip, and a check that cannot trip
reads exactly like one that passed.

**A partial total is not a total.** `weights_gb` is **absent** unless every file was
accounted for, and absent means no floor is claimed (Principle 7). A gap has two causes
worth acting on, and both are named in the sweep output: a path no `[paths]` prefix maps
to, and an incomplete shard set. A command naming no weight file at all (a fronted
proxy) likewise carries no total, since zero is the absence of a floor rather than a
floor at zero. A `.gguf` that declares no tensors while naming no chain is treated the
same way: it is a stub of a split convention this build cannot follow, and reporting its
size would reintroduce a floor that silently cannot trip.

**A stale total heals without GPU time.** The figure is derived from the command and the
filesystem, so every sweep re-stats the weight files and corrects the stored totals that
disagree, including a fully cached sweep where nothing is loaded at all. Each entry is
recomputed from its own `params`, so entries filed under a param-hash the config no
longer names are corrected too. A total is only ever replaced, never cleared: a box that
cannot see the weight directories does not wipe figures it has no way to recompute. The
param-hash covers the command and not this field, so no re-measure is ever owed for it,
which is the same reasoning that keeps `-cram` out of it (§7.4).


### 7.3 Solo residency (a footprint is a *solo* footprint)

Every delta is `occupancy with the model loaded - occupancy with the pool empty`, and
that subtraction is only a footprint while **nothing else can put a model into the
pool**. Any client that requests a model during a sample window makes llama-swap load
it, and its memory lands in the delta of the model under test. Periodic callers are
the worst version: a health probe or a RAG poller outlives whoever is at the
keyboard, fires on a cycle comparable to a sample window, and is expensive for a
reason its endpoint name does not advertise.

Three mechanisms, because the risk is not symmetric.

1. **The pool is cleared, not assumed cleared.** Unload, wait for `/running` to go
   empty, *then* wait for occupancy to settle. `/running` is the proxy's bookkeeping,
   not the device's occupancy: a model llama-swap has marked unloaded can still be
   holding memory. This is the same positive evidence §7.2 demands after a load,
   applied to the unload.

2. **Each model's baseline is read immediately before it loads**, and stored with the
   measurement as `pool_baseline`, so `abs_total - pool_baseline = d_total` is
   checkable after the fact. A once-per-sweep baseline is the dangerous shape: if the
   pool was not empty when it was taken, the baseline is too high and **every** delta
   in the sweep is short by that amount, which is the one error direction that OOMs
   (§1 of `PRINCIPLES.md`). Per-model baselines remove that failure mode rather than
   detect it.

3. **Contention is looked for from two sides**, since neither is sufficient alone. A
   baseline more than 0.25 GB above the sweep's lowest empty-pool reading means the
   pool did not come back: something was already resident. `/running` at sample time
   naming any id but the model under test means something *arrived* during the
   window. Either sets `contended: true` on the measurement and reports the model.

**What this looks like when it happens.** On the reference box, a container health
check in an unrelated service probed a readiness endpoint that embedded a short string
on every call, every 30 s, against sample windows of 25-30 s. It hit roughly six times
in seven, and the inflation was exactly the embedding model's own recorded footprint:
6.52 GB, turning a 32.16 GB entry into 38.68 GB. That arithmetic is the check to apply
by hand when a number looks wrong - **be suspicious of any delta that equals another
entry's recorded footprint**, because the store holds every number needed to test it.

`_box.json`'s `baseline` is the **lowest** settled empty-pool reading of the sweep.
Contamination only ever adds occupancy, so the minimum is the best estimate of what
the box holds with nothing loaded, which is what `build` uses as its always-resident
floor.

`contended` gates nothing in `build`, and that is deliberate: contamination *adds*,
so a contended reading is over-measured, and over-measuring wastes packs but cannot
OOM. It is reported so the operator can quiesce the box and `--force` the entries
back. Compare `allocation_confirmed`, which is the opposite direction and does gate.

It does decide one thing: **a contended reading never overwrites one recorded as
clean.** More recent is not better when the newer number is known to include memory
that is not the model's, and the stored one was taken under conditions known to be
better. The same rule that already stops a `FAILED` load from clobbering an `ok`
footprint, for the same reason: a measurement is GPU time already paid for and
nothing else deletes one. Only `contended: false` counts as clean; an entry written
before the check existed claims nothing either way and is replaced as usual.

**A re-measure that disagrees is reported.** When a fresh reading of an existing
`(model, param-hash)` differs from the stored one by more than `max(0.25 GB, 2%)`,
the sweep names both numbers and the date of the old one. Same box, same flags, two
answers: at most one is right, and the higher one is the likelier contaminated. The
new value is still written (it is the more recent evidence), but never silently.

### 7.4 Host RAM (the second budget)

A pack that fits the GPU can still exhaust the box it runs on, and that failure does
not present as anything the matrix reports: the host OOM killer picks the largest
RSS, which is a llama-server, and it reads as an unexplained upstream death.

Recent llama.cpp ships a host-side prompt cache, `-cram` / `--cache-ram`, **on by
default at 8192 MiB per llama-server process** (upstream PR 16391). The memory is
anonymous and private-dirty: the kernel cannot reclaim it, and llama.cpp evicts only
against its own cap, never against host pressure. Nothing in a llama-swap `cmd` has
to mention the flag for the process to take the memory, which is why it is easy to
miss. On a 31.7 GB box, two resident LLMs sat at 9.84 GB and 9.18 GB anonymous RSS
with 2.5 GB available, both thrashing the 8 GiB cap.

**On unified memory the two budgets overlap, and the measurement already covers it.**
Where a GPU takes a VRAM carve-out from system RAM, its GTT pool is *also* system RAM:
on the reference box `mem_info_gtt_total` is 15.49 GB out of a `MemTotal` of 30.97 GB.
So a pack leaning on GTT does spend host RAM that the host budget is checking. It is
not double-spent, because GTT pages are pinned and therefore already absent from
`MemAvailable`: across that roster `d_host` tracks `d_gtt` to within the process's own
RSS (2.88 GB of GTT against 3.98 GB of host, 1.63 against 1.76, and so on). Subtracting
GTT from the host budget on top of that would **double-count** it.

**What is measured.** `measure` reads host RAM the same way it reads the GPU pool,
and at the same moments: `total - available` (not `total - free`; reclaimable page
cache is not memory anyone is holding), sampled whenever the pool is cleared and
again when a model has settled. Each model's `d_host` is a delta over the reading
taken immediately before *it* loaded, and `_box.json`'s `host_baseline` is the lowest
reading seen with the pool verifiably empty, exactly as §7.3 defines the GPU
baseline.

**What is declared.** `d_host` is a **floor**. It is what the process had dirtied by
the time it was serving, and it cannot include the prompt cache, because that fills
as prompts are processed and the load-trigger processes one tiny prompt. The cache is
bounded by `-cram` instead, which `build` reads from the **live command**, falling
back to `host_cache_gb` when the command does not state it. Reading the cap from the
command rather than from the store is what lets a `-cram` change cost no re-measure,
and is why `-cram` is on the param-hash strip list (§4) despite affecting memory: it
affects an axis the measurement does not carry.

So, per model: `host_gb = d_host + (declared -cram, else host_cache_gb)`, and
`host_cache_gb` is `0` for a backend that holds no such cache, and `0` for a hand-set
proxy entry (a fronted service llama-swap does not start holds no host RAM of
llama-swap's; whatever it uses is already inside `host_baseline`).

**The cache is not a chat-only cost.** Measured on a `qwen3-embedding-4b-q8` server
(llama.cpp b10680, `-cram` unstated so the 8192 MiB default applies): anonymous RSS
sat at 1.64 GB after loading and reached 5.88 GB after 25 embedding requests with
distinct inputs, with the weights on the GPU throughout. An embed or rerank server is
a llama-server and fills the same cache, which is why `host_cache_gb` applies to
`llm`, `embed` and `rerank` alike. It also shows why `d_host` alone cannot be the
answer: the load-trigger's one tiny prompt leaves it at the 1.64 GB end.

**Gufo states its cache under its own flag.** A Gufo LLM (`gufo serve llm`) holds a
host prompt cache sized by `--cache-ram-bytes <bytes>`: `off` declares zero, and `0` is
Gufo's automatic size (half of free host RAM, at most 32 GiB), assumed at its 32 GiB
cap. Unstated, `host_cache_gb` applies as for llama.cpp. Gufo's task servers (`asr`,
`embedding`, `rerank`, `tts`, `decision`) hold none, whatever their type, and a host
suggestion that names `-cram` also gives the `--cache-ram-bytes` value where a Gufo LLM
holds a cache. Unlike `-cram`, `--cache-ram-bytes` stays in the param-hash: Gufo's
cache is not known to sit on the host alone, and an uncertain flag stays in the hash.

**The check.** Each emitted set is totalled as `host_baseline + Σ members` and
compared against `host_ceiling = host_budget - host_margin`, exactly mirroring the
GPU arithmetic. `on_host_overflow` decides the outcome (§1.1).

**What it reports.** Every over-ceiling set is broken into the terms that decided it:
the box `baseline`, the `measured` part (Σ `d_host`), the `caches` (Σ declared or
assumed `-cram`), how many `holders` that is across, and the heaviest members by host
cost. Alongside it, `host_over_shape` gives what the over sets have in **common** -
the range they span, a shared cache-holder count if they all have one, and any model
present in all of them (aux excluded, since it rides in everything and so
distinguishes nothing). With two hundred sets over, the shape is the actionable part
and a list of names is not.

**And it prescribes.** Everything in a set except its prompt caches is fixed, so the
largest `-cram` that set can afford is `(host_ceiling - fixed) / holders`, and the
largest uniform one that fixes the whole matrix is the tightest of those, rounded down
to a multiple of 256 MiB. `build` reports it (`host_cram_gb`), so the warning names a
value to set rather than a formula to apply.

Every cache holder counts, **including ones whose `-cram` is already declared**: a
declared cap is exactly as adjustable as an assumed one, and an operator who set one
and is still over the ceiling is precisely the person who needs the next value. Only a
set that is over with *no* cache holder at all is unfixable by `-cram`, because then
the overrun is in memory that was measured, and the tool says that rather than
suggesting a number that would not work.

**`-cram` is per entry, and should be sized per role. The uniform number is a floor.**
The prescription solves one equation with one unknown, so it prices every llama.cpp
server the same; the servers are not the same. An embedding or rerank server whose
prompts run to a few thousand tokens cannot fill 8 GiB no matter how long it runs, and
holding the default there is pure reservation. Drop those to a floor and the chat
models get the difference:

```yaml
# aux servers: a floor, because they cannot fill more
"embed":   { cmd: "… --embedding -cram 512" }
"rerank":  { cmd: "… --reranking -cram 512" }
# chat models: the remainder, which is now much larger
"chat-a":  { cmd: "… -cram 2560" }
```

Measured on the reference box: two aux servers pinned to 512 MiB freed 15 GiB of
assumption, and that is what let the LLMs run at 2560 rather than the 1792 the uniform
prescription named. Same ceiling, materially better outcome, purely from role
awareness.

The tool will not pick those values (it has no per-model prompt-length data), but it
re-prescribes against whatever you declare - so lower the cheap ones, rebuild, and the
new number tells you what the rest can afford.

**Size them from the server's own history, not from the client's.** `GET
/api/metrics/activity` (the same endpoint `ROADMAP.md` wants for recency-derived evict
costs and for per-model cache sizing) returns
`tokens.input_tokens` per request, paginated, with `tokens.cache_tokens` beside it.
That is what actually reached the server. Client-side chat files are not: on the
reference box they suggested prompts up to 89k tokens for models whose real largest in
the same window was 178, because that workload was idle. Two things about the data:

- **Segment by model.** A periodic health probe with 2-token prompts dominates the
  p50 and makes percentiles meaningless across the roster.
- **Read `cache_tokens` too.** On that box the long prompts that would have exceeded
  the cache arrived with `cache_tokens = 0` - they were not being served from it
  anyway, so sizing the cache to hold them buys nothing.

**When it does not run.** The host dimension is optional throughout and is skipped,
with a stated reason, when the box cannot report host RAM at all or when any model in
the plan has no recorded `d_host`. A partial host sum is not a smaller answer, it is
a wrong one. `build` says so rather than leaving "no host warnings" to be read as
"the host was checked and is fine".

**Why `warn` and not `exclude` by default.** The GPU fit is a proof from
measurements; the host fit contains one declared term. Silently deleting packs on the
strength of a stand-in for a flag the operator never set would be the wrong trade.
Naming them with the arithmetic is not, and `exclude` is one setting away.

### 7.4a Cheaper configurations already on disk

The store stacks one measurement per distinct set of memory flags (§2), so a model
re-measured after a context or batch change keeps both numbers. That makes the store
an answer to a question nothing was asking it: **this box has already measured what
this model costs configured differently.**

`build` reports it. For each model it names the cheapest *other* footprint on record,
when that saves at least 1 GB, with the memory tokens that differ (`-c 131072` rather
than `-c 524288 …`) and when it was measured. Sorted by saving, largest first.

Two constraints keep it honest:

- Only **confirmed** entries qualify. Offering an unconfirmed number as a smaller
  alternative would advertise a figure that may be a mid-load plateau (§7.2).
- It is **reported, never acted on**. A smaller footprint is almost always a smaller
  context or batch, which is a trade the operator makes and the tool cannot. What the
  tool can say is that the trade has a measured price on this box rather than a
  guessed one.

### 7.5 Co-residency validation (does the sum hold?)

Every footprint is measured **alone** and then summed. `validate` is the only step
that tests whether that sum holds on a given box: it loads one declared combination
for real and compares the settled occupancy against the prediction.

It picks the **tightest** declared set naming more than one loadable model. That is
the binding claim, everything smaller is implied by it, and loading it is not a risk
the operator is not already taking, because llama-swap will load exactly that
combination on demand. A single-model set proves nothing about additivity.

`--set <name>` tests a named set instead. "Implied by" is an argument about
footprints, and an operator with a specific worry (a diffusion server that allocates
transiently, a combination that failed once) should be able to put that exact
combination on the device rather than argue about it. The result overwrites
`additivity_check` either way; the record names the `combo` it tested, so which claim
it is evidence for is never in doubt.

The result goes to `_box.json` as `additivity_check`, with `error = measured -
predicted`:

- **Positive is the dangerous sign.** The models together hold more than their solo
  footprints predicted (allocator fragmentation, a shared buffer, a per-process
  driver reservation), so *every* declared combination sits closer to the ceiling
  than the plan says. It is reported against `margin`, which is the slack that has to
  absorb it, and flagged when it does not.
- **Negative is free headroom.** They share something; the plan is conservative.

`build` reads the recorded check back: an error the `margin` does not absorb is a
warning, because it means a declared combination may not fit, and a box that has
never validated is *stated* rather than warned about (unchecked is not wrong). The
number is not subtracted from the ceiling automatically: one sample of one
combination is evidence for the operator to act on by raising `margin`, not a
correction to apply behind their back.

**The scale involved.** Two readings from the reference box, an all-llama.cpp set and
an image-heavy one:

| set | models | predicted | measured | error |
|---|---|---|---|---|
| 3 LLMs + embed + rerank + whisper | 6 | 107.49 GB | 107.40 GB | -0.09 GB |
| 1 LLM + 5 diffusion + whisper | 7 | 91.97 GB | 91.87 GB | -0.10 GB |

Both negative, i.e. the models share rather than compete, and diffusion backends are
as additive as llama.cpp ones. Budget the time on an image-heavy set: an image model's
load-trigger is a full generation at `probe_image_size`, so the second row cost one
image per diffusion server, about twenty minutes.

`validate` records only a reading of exactly the combination it claims, and refuses
it in either direction:

- **A member missing.** It requires the **live** config to declare the combination,
  since llama-swap evicts to satisfy each request and will not hold models it has not
  been told may co-reside; and every member has to finish allocating, on the same
  evidence §7.2 demands of a solo measurement. Failing either puts the id in `absent`.
  A missing member makes the total look small, and small reads as "additive, plenty
  of headroom", which is the reassuring direction and the wrong one.
- **A member too many.** Anything resident that the set did not name goes in
  `intruders` (§7.3's contamination, seen from the other side). Its memory is in the
  reading, so the error comes out too high, and a too-high error is the one that tells
  an operator to shrink their matrix. A false alarm on the safety-critical output is
  worse than no reading.

## 8. Server control endpoints (llama-swap)

These are the endpoints llama-matrix depends on. Load triggers are §7.

- **Unload** - `POST /api/models/unload` unloads all models: the clean-slate
  primitive before every measurement, and the only unload the tool issues (a
  baseline is a whole-pool reading, so per-model unload would not serve it). The
  bare `GET /unload` is a **legacy fallback**, tried only when the `POST` form
  fails (older builds).
- `GET /running` → `{"running":[{"model","state","cmd",…}]}`.
  - The state set is `ready`, `starting`, `stopping`, `stopped`, `shutdown`. **Only
    `ready` is a go signal** - poll until then; treat `starting` as wait and
    `stopping`/`stopped`/`shutdown` as "do not sample" (a tearing-down model's memory
    reading is meaningless). Reading memory right at `ready` is still too early
    (KV/compute buffers allocating; see stabilize).
  - **`cmd` is the command llama-swap launched** (v251+), which is what the serving
    cross-check compares against the config (§7.1). Absent on older builds, which
    fall back to `/props`.
  - The set of ids it reports is also how solo residency is checked (§7.3) and how
    `validate` confirms a whole combination is resident (§7.5).
- `GET /upstream/<id>/props` - the loaded llama.cpp server's own view of what it
  allocated (`default_generation_settings.n_ctx`, `total_slots`); the §7.1 fallback
  where `/running` reports no `cmd`. Absent on image and STT backends.
- `GET /v1/models` - the served roster, used to explain a failed load and as
  `apply`'s liveness check. (`unlisted` models are hidden from it but still
  requestable, which is why the worklist comes from the `models:` map instead.)

## 8a. Version & compatibility

- **Requires a llama-swap build with the matrix engine** (Groups V2 / Swap Matrix,
  merged upstream via PR #646 - not experimental). Probe by loading a config with a
  `matrix:` block and confirming a clean reload (no "must use either groups or
  matrix" / unknown-key error).
- **The serving cross-check is sharper on v251+**, where `GET /running` reports each
  model's launched `cmd` (§7.1). Below that it falls back to comparing context
  through `/props`, which no image or STT backend answers, so those stay
  `unverified_serving`.
- **Full model ids in sets require v243+**; older matrix builds may need `vars`.
  llama-matrix targets current llama-swap - pin and test against a known version, and
  re-verify the 1000-combination expansion cap (§3) against the build you pin (the
  solver became symbolic in v244; the cap still lives in `matrix_dsl.go`).
- Because upstream iterates quickly on the matrix engine, treat the tested version
  range as part of the contract and watch releases for memory-awareness landing
  (which would change the `build` half's value - see `ROADMAP.md`).

## 9. Not in the schema (explicitly)

- No per-model hand-written footprints in `llama-matrix.toml` - footprints live
  only in the `measurements/` store, only from a real measurement.
- No `groups:` output - llama-matrix emits `matrix:` only (the memory-aware engine).
- No idle-TTL policy management - residency is demand-driven via the matrix; TTLs
  are the operator's concern in `config.yaml`.
