# SPEC.md - schemas & contracts of record

The authoritative definitions. When this file and the code disagree, the **code
wins and this doc is the bug** - fix the doc (Principle #10). Covers: the
`llama-matrix.toml` policy schema, the per-model measurement-store schema, the
routing llama-matrix writes for each llama-swap router, the param-hash, the
llama-swap config parsing contract, model-type derivation, load triggers, the
endpoints it depends on, the `apply` and `drift` contracts and the `--json`
shapes. Compiled into `--llm`.

**Units.** Every figure the tool calls GB is a GiB (2^30 bytes), which is what the
GPU sensor reads. The capacity router's pools and usages are whole MiB (§3.2).

| § | contract |
|---|---|
| 1 | `llama-matrix.toml`: the policy |
| 2 | the measurement store |
| 3 | the routing output: `routing.router` for the capacity and matrix routers |
| 4 | the param-hash |
| 5 | llama-swap config parsing |
| 6 | model-type derivation |
| 7 | load triggers and what a measurement must prove |
| 8 | llama-swap endpoints used |
| 9 | `build --apply`: writing the config |
| 10 | `drift` |
| 11 | `--json` shapes |
| 12 | version & compatibility |
| 13 | not in the schema |

---

## 1. `llama-matrix.toml` - policy

llama-matrix's own config, separate from llama-swap's `config.yaml`. All keys are
optional; omission takes the documented default. Scalars are managed by
`llama-matrix configure`; structured tables are hand-edited.

```toml
# ---- scalars (managed by `llama-matrix configure set …`) ----
config      = "config.yaml"              # path to the llama-swap config.yaml
endpoint    = "http://localhost:8080"    # llama-swap base URL
router      = "capacity"                 # capacity | matrix (deprecated)  (§3)
budget      = 50.0                       # GB llama-matrix may plan against.
                                         #   Omit → auto-detect the physical total.
margin      = 4.0                        # GB safety slack inside the budget.
host_budget = 31.7                       # GB of HOST RAM to plan against (§7.4).
                                         #   Omit → the total `measure` detected.
host_margin = 4.0                        # GB safety slack inside the host budget.
host_cache_gb = 8.0                      # GB of host prompt cache to assume per
                                         #   llama-server when `-cram` is unstated.
on_host_overflow = "warn"                # warn | exclude | error  (host RAM, §7.4)
max_models_per_set        = 5            # cap on models resident at once (§1.4)
max_cache_holders_per_set = 3            # cap on prompt-cache holders resident at once (§1.4)
on_overflow = "group"                    # group | error  (matrix router: too many packs)
on_unconfirmed  = "warn"                 # warn | exclude | error  (unconfirmed footprints, §7.2)
probe_image_size = "1024x1024"           # WxH the image load-trigger generates at (§7)

# ---- structured tables (hand-edited) ----

[paths]                    # container → host weight-dir mapping. Omit if native.
"/models"    = "/srv/llama/models"
"/sd-models" = "/srv/llama/sd-models"

[roles]                    # override the type-derived role assignment.
# A NON-EMPTY list REPLACES the derivation for that role -- it is the COMPLETE set,
# so a type-derived model not named here is demoted to an ordinary model. Omit or
# leave empty to derive from model type. Why it is authoritative: ARCHITECTURE §4.2.
# `images` is read by the matrix router only.
aux    = ["embed-id", "rerank-id", "whisper-id", "tts-id"]
images = ["image-a", "image-b"]

[types]                    # per-id model-type override; see §6.
# Type is derived from the launch command and decides the LOAD TRIGGER, so a backend
# the derivation does not recognise falls back to `llm`, gets sent a chat completion,
# and fails to load. Name it here instead. One of: llm, embed, rerank, stt, image,
# tts, decision, tts-proxy. An unrecognised value is an error, not a no-op.
"my-sd-fork" = "image"

[groups]                   # DISTINCT model ids of which at most one is resident at a time.
# Capacity router: a pool `group_<name>` of 1 that each member uses 1 of (§3.2).
# Matrix router: one `(a | b | c)` alternation sized by its largest member (§3.4).
# Applies to ANY model type, images included, whenever declared: there is no switch.
gemma  = ["gemma-27b-q4", "gemma-27b-q4-nothink", "gemma-27b-abliterated-q5"]
images = ["flux", "chroma", "z-image"]   # one diffusion server at a time

[evict_costs]              # which model llama-swap keeps under pressure (§1.3).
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

[evict_costs.models]       # per-model-id overrides, which win over the type tier.
"qwen3-coder-30b" = 40
```

### 1.1 Scalar semantics

| key | type | default | notes |
|---|---|---|---|
| `config` | string (path) | `config.yaml` | the llama-swap config.yaml (relative to the working dir); written by `setup`, overridable per-run with `--config` |
| `endpoint` | string (URL) | `http://localhost:8080` | llama-swap address; also `--endpoint` per run |
| `router` | enum | `capacity` | which llama-swap router `build` plans and writes (§3). `capacity` = pools and per-model usage (llama-swap v267+). `matrix` = declared co-residency sets (llama-swap v244+), **deprecated**: it keeps working, every build under it warns, and it is the one-key rollback (set it, `build --apply`, and the capacity keys are removed) |
| `budget` | float (GB) | *auto-detected total* | hard cap; resolution: `--budget` > this > detected total > **error** |
| `margin` | float (GB) | `4.0` | `ceiling = budget − margin`; also `--margin` per run. Stays outside the capacity router's `gpu` pool |
| `host_budget` | float (GB) | *the host total `measure` recorded* | the **host RAM** side of the fit (§7.4). A combination that fits the GPU can still exhaust the box |
| `host_margin` | float (GB) | `4.0` | `host_ceiling = host_budget − host_margin` |
| `host_cache_gb` | float (GB) | `8.0` | host prompt cache to assume per llama-server whose command does not state `-cram` (or per Gufo LLM that does not state `--cache-ram-bytes`). llama.cpp's own default is 8192 MiB **per process** and is taken whether or not the flag appears; a command that states the flag uses its own value, and a backend with no such cache takes `0`. The one assumed term in the host arithmetic (§7.4) |
| `on_host_overflow` | enum | `warn` | what the host-RAM side decides. Capacity router: `exclude` or `error` makes host RAM the `ram` pool, so llama-swap keeps resident models within the host ceiling; `warn` writes no `ram` pool and `build` says so. Matrix router: `warn` = emit an over-ceiling set and name it with the arithmetic; `exclude` = leave it out (a safe under-declaration); `error` = refuse. `warn` is the default because one term of the sum is a declared cap rather than a measurement |
| `max_models_per_set` | integer ≥ 1 | *no cap* | at most this many models resident at once (§1.4). Capacity: the `models` pool. Matrix: a cap on every declared set |
| `max_cache_holders_per_set` | integer ≥ 1 | *no cap* | as above, counting only the models that hold a host prompt cache (§7.4). Capacity: the `caches` pool |
| `on_overflow` | enum | `group` | **matrix router only**: what `build` does when the roster has too many maximal packs to enumerate (more than 1024, or past the enumeration's work budget). `group` = keep the packs found so far and warn (a safe under-declaration); `error` = refuse |
| `on_unconfirmed` | enum | `warn` | what `build` does with a footprint whose allocation was never confirmed (§7.2, and every entry written before that was recorded). `warn` = plan with it and name it (under the matrix router, *and* the sets that depend on it); `exclude` = treat it as unmeasured (capacity: the model runs alone, §3.2; matrix: it is left out of the matrix), a safe under-declaration either way; `error` = refuse to build |
| `probe_image_size` | string `WxH` | `1024x1024` | resolution the image load-trigger generates at. A diffusion model's allocation scales with it, so this decides what an image footprint **means** - probe at the size you serve, since a footprint measured at 256x256 is only a floor for anything larger |

### 1.2 The `configure` surface

`configure` manages **only scalars** (§1.1), via a single `SETTINGS` source of
truth (dotted key ↔ TOML path, value domain, description, default):

```
llama-matrix configure list            # every scalar + its effective value
llama-matrix configure keys            # settable keys (feeds shell completion)
llama-matrix configure get budget
llama-matrix configure set budget 50   # validates, writes comment-preserving
llama-matrix configure set router matrix
llama-matrix configure unset budget    # revert to default (auto-detect)
```

Values accept friendly forms (enums case-insensitive; floats plain; a count of `0`
is rejected, since unset is what means "no cap"). Writes use a comment-preserving
TOML editor, so hand-written comments and the `[paths]`/`[roles]`/`[groups]`/
`[types]`/`[evict_costs]` tables survive. Structured tables are **not** settable
here; edit them directly.

### 1.3 `[evict_costs]`: which model llama-swap keeps

When a request needs room, llama-swap evicts running models, and both routers
choose what to evict by the **summed `evict_cost`** of the models they would
evict: the capacity router takes the eviction plan with the lowest sum among those
that fit every pool (§3.2), the matrix router the declared set that minimises it
(§3.3). So a cost is a **keep** weight: higher = costlier to evict = prefer to
keep. Positive integers only.

Every model is written with a cost (capacity: every model in the config, in its
stanza; matrix: every model in the matrix, under `evict_costs`), resolved in this
order:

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

A model with no measurement is priced as an `llm` (its type is unknown to the plan).

**The tier follows what a model IS, not which pool it rides in.** What a model costs
to reload is a property of the model, so a `[roles]` list that demotes an embedding
model out of `aux` leaves it on the `embed` tier rather than pricing a two-second
reload like a hundred-second one.

**Why `image` sits above the service tiers despite reading as 2 s.** `load_s` measures
time to `ready`, and a diffusion server is ready long before it allocates (§7.2); the
first generation after a reload pays for it. The cheap reading is an artefact of where
the measurement stops, and the tier reflects the real cost rather than the number.

The `llm` tier scales with the image models rather than resting on a constant,
because the guarantee wanted is "keeping a second conversational model beats keeping
every idle image server" - which is a fact about how many there are, not about any
one number. llama-swap minimises the **summed** cost of what it evicts, so "prefer
one X over N Ys" can only be written as `cost(X) > N x cost(Y)`; that is a property
of the objective, not of the models.

The consequence is worth seeing plainly: the `llm` tier is partly a function of how
many image models the roster has. Five at tier 5 put it at 26, ten put it at 51. Pin
`llm` explicitly to stop that, and the build **warns if the pin does not clear the
image costs' sum**, because below it llama-swap drops a conversational model to keep
image servers nothing has touched. A matrix **heavy** is an llm and takes the llm
tier: it occupies exactly one declared set, so a tier of its own would change the
outcome only when an image is requested beside it, and there the llm tier is
already the one that keeps it.

**House models.** `[evict_costs.models] "my-model" = 100` makes one model expensive to
evict, so it is evicted only when nothing cheaper frees enough room.

**What these tiers cannot express is recency.** A cost is static, so a model that has
not been touched in hours is priced exactly as it was when it was hot. Two same-tier
models that do not fit together still alternate, and no ordering of the tiers fixes
that. See `ROADMAP.md`'s *evict_cost from recency*, which also records why pricing by
reload latency *alone* would be worse than this.

Costs are keyed by **model id**, not by logical unit, so an override on one quant of a
collapsed model leaves its twins on the type tier. Under the matrix router a
`[evict_costs.models]` key naming no model in the matrix is a warning (a typo, or a
model that is unmeasured or excluded); a `0` or a value above 1000000 is rejected
when the policy is read.

Costs choose among plans that **already fit**: they never change a footprint, a pool,
the fit predicate or the knapsack.

### 1.4 Capping how many models are resident at once

Three things bound what may be resident together, and they are not
interchangeable:

| bound | knob | unit |
|---|---|---|
| VRAM | `budget` − `margin` | gigabytes, always enforced |
| host RAM | `host_budget` − `host_margin` | gigabytes, enforced per `on_host_overflow` |
| **how many** | `max_models_per_set`, `max_cache_holders_per_set` | a count |

A count is the axis no quantity can express. Use it for what scales per *process*
rather than per gigabyte: llama-swap's own swap churn, file descriptors, scheduler
pressure, or a rule of thumb you want the plan to respect.

**What counts as one.**

- Under the **capacity router** each cap becomes a pool (§3.2): every non-aux model
  uses 1 of `models`, and every non-aux model holding a host prompt cache uses 1 of
  `caches`. **Aux models are not counted**: they are reserved up front and use 0 of
  every pool.
- Under the **matrix router** each `&`-joined member is one. An alternation `(a | b)`
  is **one**, because llama-swap loads a single member: grouping models is therefore
  also how you spend fewer slots. `+aux` expands and each aux member counts, because
  each is resident.
- Under both, a **proxy entry does not count at all** (§6): it fronts a service
  llama-swap does not allocate for, so it is reserved overhead like `margin`, not a
  unit to schedule.

**`max_cache_holders_per_set` is the sharper of the two.** A llama.cpp server (or a
Gufo LLM) holds a host prompt cache (§7.4) and nothing else on a typical roster does,
so an image, STT or proxy entry costs a model slot but no cache slot. Where
`host_budget` cannot help because the store has no `d_host` yet, this bounds the
same resource by counting instead of measuring. Where it can, prefer `host_budget`:
it is a measurement, and this is a proxy for one.

**Choosing values.** Start from what the box has, not from a round number:

- `max_cache_holders_per_set` ≈ `(host RAM − host_baseline − headroom) / cache size`,
  where cache size is `-cram` if declared and `host_cache_gb` (8 GB) if not. On a
  31 GB box with a 6 GB baseline and 8 GB caches, that is two, maybe three.
- `max_models_per_set` is the blunt one: pick it from process-level limits or from
  what you are willing to have swap at once. Under the matrix router aux comes off
  the top; under the capacity router it does not.

Unset costs nothing: there is no `models` / `caches` pool, and the matrix
enumeration sees no bound. A cap can only ever remove co-residency, so it cannot
make a plan less safe (Principle 1).

#### 1.4.1 Caps under the matrix router (deprecated)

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
the *grid*, not the boundary, and after setting a cap re-check what `-cram` it
affords.

**The counter-intuitive part: a cap can make the block bigger.** Packs are maximal by
GB, so capping cardinality makes *every* combination of exactly the capped size
maximal. A 14-unit roster capped to three units per pack emits up to C(14,3) = 364
packs where it emitted 208 uncapped, and capped to four, C(14,4) = 1001, close to the
1024-pack bound `on_overflow` guards. The cap declares strictly *less* co-residency
and strictly *more* sets.

**How it is enforced, and why that matters.** The caps go into the knapsack, not into
a filter over the finished block. llama-swap treats any subset of a declared set as
valid, so dropping an over-cap six-member pack afterwards would take with it the
five-member combinations it licensed. Instead "maximal" means *no further unit fits,
in GB or in slots*. A final guard re-derives each emitted set's counts from its
expression and fails the build if one is over, which is an independent check of the
same claim rather than a restatement of it.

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
  "vram_total": 96.0,         // GB dedicated VRAM, only where the pool also spans GTT (AMD); omitted otherwise
  "host_total": 31.7,         // GB host RAM on the box (§7.4); omitted where unreadable
  "host_baseline": 4.2,       // GB host RAM held with nothing loaded (§7.4)
  "date": "2026-01-01",       // last sweep (`measure --box-only` leaves it; it rewrites `written_by`)
  "additivity_check": { "combo": ["a","b","c"], "predicted": 73.15, "measured": 73.15, "error": 0.0 },
                              // written by `validate` (§7.5); absent until it has run
  "written_by": "2.0.0"       // the llama-matrix version that last wrote the store
}
```

A build reading a store whose `written_by` is newer than itself warns that fields it
does not know are being ignored.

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
      "pool_source": "gauge", // optional, with load_total: gauge | load_line
      "d_vram": 48.77, "d_gtt": 0.27,           // optional; omitted, never 0, when unknown
      "abs_total": 49.21, "abs_vram": 48.92, "abs_gtt": 0.29,
      "load_s": 42.0,         // seconds to ready
      "allocation_confirmed": true,   // was the load-trigger seen to finish? (§7.2)
      "serving_verified": true,       // did the served command match the hashed one? (§7.1)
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
on a miss it looks for the same param-hash under an id the config does not name, and
adopts that footprint instead of re-loading. Sound for the same reason the cache is -
an equal hash is an equal memory command, so the same weights under the same
footprint-affecting flags - and bounded to ids the config has dropped, because
adopting from a **live** id would quietly stop measuring it (two ids sharing a hash,
such as a `-nothink` twin, are each loaded, and those independent readings are
what makes a disagreement between them visible). Only a confirmed entry is adopted.

> **The per-pool fields are optional.** `d_vram`/`d_gtt`/`abs_vram`/`abs_gtt` are
> written only by a backend that can separate pools (AMD `amdgpu` sysfs, which reads
> `mem_info_vram_used` + `mem_info_gtt_used`). A single-pool or unified-memory
> backend (NVIDIA, Apple Silicon) **omits them entirely** rather than writing `0`, so
> a recorded `0` always means a measured zero and never "not measured". `build`
> consumes only `d_total` either way.
>
> An entry carrying a literal `0` in all four alongside a nonzero total comes from a
> writer that did not make the distinction: a nonzero total cannot hold zero in
> *both* pools, so that combination is recognised as unpopulated and cleared to
> "unknown" on read (there is no per-entry schema version; `_box.json`'s
> `written_by` is box-level).

> **`allocation_confirmed` is evidence, not decoration.** `status: "ok"` says a number
> was recorded; this says the number is **complete** - the load-trigger was seen to
> finish, and occupancy then stopped moving (§7.2). A footprint recorded without it may
> be a mid-load plateau, which under-counts the plan, the one error direction that
> OOMs. `false` and *absent* carry the same weight (absent = the writer recorded no
> confirmation), so every entry in a store written without the field is unconfirmed
> until re-measured; `measure` treats such an entry as a cache **miss** and `build`
> applies `on_unconfirmed`. `serving_verified` is the §7.1 sibling and is informational: it is
> permanently unobtainable on some backends, so nothing gates on it.
>
> `peak_total` is the highest delta over baseline seen while the model was allocating,
> recorded because a diffusion step can transiently allocate above what it leaves
> resident. Nothing consumes it (`build` plans against `d_total`); it exists so
> peak budgeting has data to work from. On the reference box the gap is small and
> highly reproducible: across five diffusion models at `1024x1024` the peak sits
> 0.47-0.73 GB above the resident footprint (3-7%), matching to the hundredth of a GB
> across sweeps twenty days apart, well inside the default 4.0 GB `margin`. It scales
> with `probe_image_size`, as the footprint does. A llama.cpp model's peak equals its
> resident footprint. `weights_gb` totals the weights the command loads (§7.2), and is
> absent rather than partial when any of them could not be accounted for.

> **`load_total` is set where the load is not the ceiling.** A Gufo server (`gufo
> serve <task>`) reserves a shared state pool when it loads and maps it only as
> sessions fill, so the occupancy read at load is short of what the model comes to
> hold with its sessions deep. For such a model `measure` reads the reserved pool once
> the model is `ready`, from the `gufo_shared_state_bytes` gauge in
> `/upstream/<id>/metrics` (`pool_source: "gauge"`), else from `state_reserved_mib` in
> the last `event=load_completed` line llama-swap's `/logs/stream/upstream` buffer
> holds for the model's first `--served-model-name` (`pool_source: "load_line"`). It
> records `d_total = load + pool` and keeps the load figure in `load_total`, so `build`
> plans against the ceiling and a re-measure records the ceiling again. Where neither
> source answers, `d_total` is the load figure and the entry is recorded unconfirmed
> (§7.2), with the reason, so `on_unconfirmed` decides rather than an optimistic number.

**Consumer rule (build):** for each model, compute its param-hash from the *current*
config, read `measurements/<id>.json`, and select `measurements[hash]`.

**A hash miss is a miss.** The param-hash covers every flag known to affect the
footprint, so an entry under a *different* hash was measured under different memory
flags and is not this model's footprint: reusing it would report a cache hit,
skip the re-measure, and plan against a stale number (the exact under-count §1 and
§6 exist to prevent). The sole exception is a **hand-set proxy entry**: a model typed
`tts-proxy`, which is excluded from the measure worklist and so is keyed by hand
rather than by a config-derived hash (§6). Such an entry resolves without a hash
match, and only when it is the model's *only* `ok` entry. The carve-out is on the
model's **type**, never on "this model happens to have one measurement".

Use `d_total` for fit math. `FAILED` entries carry no footprint and are excluded
(including at a matching hash). A model with no `ok` measurement at the current hash
is planned without one, with a warning: under the capacity router it runs alone
(§3.2), under the matrix router it is left out. **Missing is never treated as fits.**

**Retention & prune:** nothing is auto-deleted - a model removed from the config
keeps its file (re-adding hits the cache). A `FAILED` result likewise never overwrites
an existing `ok` footprint at the same hash: a bad load in one sweep (a rejected
trigger, a timeout during a `--force` re-measure) is no evidence against the stored
number, and clobbering it would silently drop the model from every future plan. The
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

## 3. The routing output

`build` plans for the router `router` names (§1.1) and writes it into llama-swap's
`routing.router`. Both routers are planned from the same resolved footprints, the
same ceiling, host arithmetic, aux reservation and eviction tiers.

### 3.1 Placement, markers and the legacy form

- The output is the `router:` child of a top-level `routing:` mapping:
  `routing.router.use` is `capacity` or `matrix`, and `routing.router.settings`
  holds that router's settings. Other children of `routing:` (for example
  `scheduler:`) are kept. When the config has no `routing:`, one is appended at the
  end of the file.
- The line directly above `router:` is the router marker:

  ```
  # -- router generated by llama-matrix; do not edit (llama-matrix.toml is the policy) --
  ```

  The first lines inside `router:` are comments carrying the plan's figures and
  warnings (`# budget … | baseline … | margin … | ceiling …`, `# WARNING: …`). They
  are informational; `drift` ignores comments (§10).
- Under the capacity router each model stanza also carries generated keys (§3.2),
  headed by the model marker:

  ```
  # -- generated by llama-matrix; do not edit (llama-matrix.toml is the policy) --
  ```

  Under the matrix router no stanza carries generated keys, so writing it removes
  any the capacity router left.
- **Legacy removal.** A top-level `matrix:` or `groups:` is llama-swap's legacy
  routing form, and llama-swap refuses a config carrying both forms. Every
  `build --apply` therefore removes a top-level `matrix:` and `groups:` in the same
  write, together with the `# ==== GENERATED matrix block (llama-matrix) ====`
  header comment (and the comment lines under it) where one heads the block.

**Preview.** A bare `build` prints what `apply` would write as one YAML document:
`routing:` with the router subtree, and under the capacity router a `models:`
mapping holding **only the generated keys** of each model, each id commented with
its basis (§3.2). `--out FILE` writes the same preview to a file. It is a preview,
not a config: `apply` writes the keys into each stanza of the real config.

### 3.2 The capacity router (default)

llama-swap's capacity router (v267+) is given named integer pools and, per model,
how much of each pool it uses; it loads any combination whose usage fits every pool.
It does not measure. llama-matrix supplies the numbers.

```yaml
routing:
  # -- router generated by llama-matrix; do not edit (llama-matrix.toml is the policy) --
  router:
    # budget 111.5 GB | baseline 0.16 | margin 4.0 | ceiling 107.5 | aux reserved 1.9 GB (whisper, tts-1)
    use: capacity
    settings:
      capacity:
        pools:
          gpu: 107970   # MiB of GPU memory, after margin, baseline and aux
          ram: 22650   # MiB of host RAM, after margin, baseline and aux
          models: 6   # models resident at once, aux not counted
          group_images: 1   # one of this [groups] entry at a time
models:
  chat-a:
    cmd: …
    # -- generated by llama-matrix; do not edit (llama-matrix.toml is the policy) --
    capacities: {gpu: 71394, ram: 4332, models: 1, group_images: 0}
    evict_cost: 31
```

**Pools.** `routing.router.settings.capacity.pools`, in this order, each a whole
number:

| pool | present when | size |
|---|---|---|
| `gpu` | always | `budget − margin − baseline − aux_gpu`, in MiB |
| `ram` | the host side can be planned (§7.4) **and** `on_host_overflow` is `exclude` or `error` | `host_budget − host_margin − host_baseline − aux_host − spill`, in MiB |
| `models` | `max_models_per_set` is set | the cap |
| `caches` | `max_cache_holders_per_set` is set | the cap |
| `group_<name>` | a `[groups]` entry has at least one non-aux member with a footprint | `1` |

`aux_gpu` and `aux_host` are the summed `d_total` and host cost of the aux models.
`spill` is what a full GPU pool takes from host RAM beyond dedicated VRAM,
`max(0, ceiling − vram_total)`, on a device whose pool spans VRAM and GTT (`vram_total`
in `_box.json`, written by `measure` and by `measure --box-only`, which re-reads the
box's totals and loads nothing; 0 when the box records none). Every host reading is taken with one
model loaded, below the VRAM line, so none of them contains that overflow: a
combination that fills the `gpu` pool would otherwise take host RAM nobody is charged
for. The router header says how much `ram` holds back. A `ram` pool of zero or less is
an error, as for `gpu`.
A group's pool name is `group_` plus its name with every character outside
`[A-Za-z0-9]` replaced by `_`. A `gpu` pool of zero or less is an error: the build
refuses rather than write a pool nothing fits in. With `on_host_overflow = "warn"`
there is no `ram` pool and `build` says so: host RAM is reported, not decided.

**Per-model lines.** Every model in the config's `models:` map that has a `cmd`
(selectors and virtual ids carry none) gets, as the last keys of its stanza, the
model marker and then exactly two lines, each in flow style on one line:

```
capacities: {<pool>: <usage>, …}
evict_cost: <cost>
```

`capacities` names **every pool**, zeros included, in pool order, so the line says
what the model costs rather than leaving it to llama-swap's defaults. Rebuilding with
one changed value changes one line. `evict_cost` is the model's cost from §1.3.

**Usage, by basis.** Each model has a basis, shown as the comment on its id in the
preview and as `basis` in `--json`:

| basis | who | usage |
|---|---|---|
| `aux` | the aux role (§1 `[roles]`, else type-derived) | `0` in every pool: aux is reserved up front, out of `gpu` and `ram` |
| `measured` | a measured model | `gpu` = `d_total`; `ram` = `d_host` + its prompt cache (§7.4); `models` = 1; `caches` = 1 if it holds a host prompt cache, else 0; `group_<name>` = 1 for its own group, else 0 |
| `hand-set` | a `tts-proxy` entry, whose footprint is the operator's (§6) | as `measured`, except `ram`, `models` and `caches` are 0 (§1.4, §7.4) |
| `alone` | no usable measurement, excluded by `on_unconfirmed = "exclude"`, or larger than a pool | **every pool in full** |

The prompt cache in `ram` is the command's `-cram`, a Gufo LLM's `--cache-ram-bytes`,
or `host_cache_gb` when the command states neither (§7.4).

**Rounding.** GB are converted at 1024 MiB per GB. Every usage is rounded **up**
to a whole MiB and every pool **down**, so rounding only ever makes the plan more
conservative. The `margin` stays outside the `gpu` pool.

**Alone.** A model charged every pool in full fits only into an empty box, so
llama-swap still serves it, but only by itself. That is what keeps an unknown
footprint from reading as free (an absent `capacities` would read as zero). A model
whose measured usage exceeds a pool is charged the same way, and a warning names the
pool it is too large for: even alone, loading it may run out of memory.

**How llama-swap uses it** (llama-swap's behaviour, as read from its source). On a
request for a model that is not running, it looks for a set of running models to
evict so that the request fits every pool. It never evicts a model that is serving a
request (the request queues until the model drains); among the eviction plans that
fit it takes the lowest summed `evict_cost`, then the fewest evictions, then sorted
ids. The search is bounded (100k nodes, from a greedy seed), so on a very wide
roster the chosen plan can be a good one rather than the best. When it evicts, it
logs a line `capacity: model=… evict=… pools=… search_nodes=… search_limited=…`:
that line is the evidence that the capacity routing is live. `capacities` and
`evict_cost` are per-model keys only, so they live in each model stanza of the same
file (llama-swap's `-config-dir` refuses a model id defined in two files).

### 3.3 The matrix router (deprecated)

Selected with `router = "matrix"`. It keeps working and writes llama-swap's matrix
router under `routing.router` (llama-swap v244+); every build under it warns that it
is deprecated, and the warning is also the first `# WARNING:` comment in the block.
It declares, as named sets, which model combinations may be resident together.

```yaml
routing:
  # -- router generated by llama-matrix; do not edit (llama-matrix.toml is the policy) --
  router:
    # budget … | baseline … | margin … | ceiling …
    # N packs, M heavies, aux rides along (X GB). …
    use: matrix
    settings:
      matrix:
        evict_costs:   # higher = costlier to evict = prefer to keep; …
          chat-a: 31
          embed: 3
        sets:
          aux: "embed & whisper"   # ride-along (…)
          pack1: "chat-a & +aux"   # …
```

`settings.matrix` has up to three keys:

- **`vars`** - short alias → model id, for readable expressions. A var name wins
  over an identical model id; minted aliases would be kept to **≤8 alphanumeric
  characters** (the schema-safe bound). llama-matrix **emits none**: sets reference
  full model ids directly (valid on llama-swap v243+).
- **`evict_costs`** - positive integers, default 1. Higher = costlier to evict =
  prefer to keep. llama-matrix emits one for **every** model in the matrix, so the
  block states what llama-swap will do rather than leaving it to be re-derived; the
  numbers come from `[evict_costs]` (§1.3). A model left out of the matrix gets none.
- **`sets`** - named **DSL strings** (not lists), one per line:
  `<name>: "<expression>"   # <size and members>`.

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

**llama-swap on a request for X:** if X is running, forward; else among all declared
combinations containing X, pick the one minimizing the eviction cost of running
models not in it, evict the rest, start X.

**No fan-out cap.** llama-swap v244+ solves the matrix symbolically, at a cost linear
in the number of sets, so a set is never dropped for how many combinations it
expands to, and thousands of sets are fine. The bound that remains is on the
enumeration inside llama-matrix: more than 1024 maximal packs, or a walk past its
work budget, is handled by `on_overflow` (§1.1). Beside one base, at most 64 image
choices are declared; the rest are dropped with a warning (a safe
under-declaration).

**Covered sets are pruned.** A set is dropped when another set allows every
combination it does: each of its `&` terms (with `+ref`s expanded) maps to a distinct
term of the other set offering at least the same ids (a bipartite matching). Of two
sets that cover each other the first is kept. A set referenced by `+name` is never
dropped, or the block would dangle.

### 3.4 Matrix set shapes

| set | form | meaning |
|---|---|---|
| `aux` | `embed & rerank & whisper` | ride-along pool (`&`) |
| `g_<name>` helper | `(q4 \| q6 \| q8)` | a logical model's alternatives (`\|`), referenced by `+g_<name>` - emitted **only** for a unit with more than one member (a collapsed model or a `[groups]` entry) |
| `images` | `img1 & img2 & +aux` | all image models co-resident (`&`), any subset valid |
| `pack<N>`, `pack<N>_<k>` | `single-a & +g_multi-b & img1 & +aux` | a maximal fitting combination of logical models, plus one maximal choice of the images that fit in what they leave; `_<k>` numbers the further choices |
| `llmimg_<id>`, `llmimg_<id>_<k>` | `+g_a & img1 & (img2 \| img3) & +aux` | one logical model + one maximal fitting image choice |
| `heavy_<id>`, `heavy_<id>_<k>` | `(q4 \| q6) & img1 & +aux` | a heavy unit alone + one maximal choice of the images that still fit |

**Reference rules:** a logical model with a single member is referenced by its
**bare id** (`chat-a`); one with several gets a `g_<name>` helper set (the
`(a | b | …)` alternation) and is referenced by `+g_<name>`. `aux` is referenced by
`+aux` (omitted entirely when there are no aux models); in the matrix, aux takes a
model slot (§1.4). Quant slots and mutually-exclusive units → `|`; co-resident pools
(images, multi-unit packs) → `&`. Every emitted set satisfies `baseline +
Σ(members at max quant) + aux_cost ≤ ceiling` (ARCHITECTURE §4.6) or the build fails.
In `<id>` set names, characters outside `[A-Za-z0-9_]` become `_`.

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
pair splits it and costs one measurement, and the only notice is that the next
`measure` loads that model. That is the rule working, not failing - but it is not
discoverable before the fact. When a newly-split hash disagrees with its sibling,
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
  (b) **selectors / virtual model ids** (entries with no `cmd`, which are not
  loadable servers) - `measure` skips them. The set of ids to measure *is* the
  config - never a parallel hand-kept list.
- **`cmd`** - the launch command scalar (folded `>` or literal `|`), normalized to
  one line, then macro-expanded. First token is the binary.
- **type** - derived from `cmd` (§6), never a hardcoded id-set.
- **primary file** - the first match of `--diffusion-model`, `-m`, `--model`,
  `--llm`.
- **path mapping** - a container path is resolved to a host path via `[paths]`;
  unmapped paths pass through unchanged (native deployments).
- **Unknown keys are tolerated.** llama-swap has many model-level keys llama-matrix
  doesn't consume (`cmdStop`, `unloadTimeout`, `concurrencyLimit`, `capabilities`,
  `filters`, `metadata`, `name`, `description`, …). The parser ignores unrecognized
  fields, never fails closed on them - and the structural edit (§9) preserves every
  key it does not generate.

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
their `measurements/<id>.json` by hand (often ~0 GPU), and `build` names them as
hand-set. A proxy is charged no host RAM and no model slot, so a model typed
`tts-proxy` (by `[types]`) whose command starts a real server draws a warning naming
it.

Gufo serves every task from one binary, so its commands are typed by the word after
`serve`, ahead of every other rule. The binary has to be the command's first word, by
name or by path. A Gufo command is never a proxy entry, though a Gufo LLM may name no
weight file (it can resolve pinned weights).

**`[types]` overrides the derivation, per id** (§1). The derivation reads the binary
and flags, which covers llama.cpp, stable-diffusion.cpp, whisper.cpp and Gufo and falls back
to `llm` for anything else. That fallback is not harmless: type picks the **load
trigger** (§7), so an unrecognised image backend is sent a chat completion, fails to
load, and is planned without a footprint, with a reason that points at the wrong
thing. The override is a *declaration about a backend*, not a measurement, which is
why it is hand-edited and why an unrecognised value is rejected rather than ignored -
a silently inert override would leave exactly the failure it was written to fix.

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
(the param-hash's token set, §4), so the port llama-swap assigns and the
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

A model id missing from `GET /v1/models` is a **hint** only, for explaining a failed
load: an `unlisted` model is absent from that roster and still loadable (§8).

### 7.2 Allocation confirmation (`ready` is not `allocated`)

llama-swap reports a model `ready` when its upstream answers HTTP. For llama.cpp that
is after the allocation; for a **lazily-allocating backend it is not**. sd-server serves
immediately and allocates its weights and compute buffers when a generation runs, so
a footprint sampled at `ready` can be **under half** the truth, and is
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
It does not apply to a Gufo task server (`asr`, `embedding`, `rerank`, `tts`,
`decision`): those keep part of what their command names off the GPU or load it on
demand, so a correct reading sits well below the files (a decision server measured at
23.2 GB against 31.6 GB of named weights, matching what Gufo reports on the device).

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
recomputed from its own `params`, so entries filed under a param-hash the config does
not name are corrected too. A total is only ever replaced, never cleared: a box that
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
   checkable after the fact (for a Gufo server, `abs_total - pool_baseline =
   load_total`, §2). A once-per-sweep baseline is the dangerous shape: if the pool was
   not empty when it was taken, the baseline is too high and **every** delta in the
   sweep is short by that amount, which is the one error direction that OOMs (§1 of
   `PRINCIPLES.md`). Per-model baselines remove that failure mode rather than detect it.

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
so a contended reading is over-measured, and over-measuring wastes room but cannot
OOM. It is reported so the operator can quiesce the box and `--force` the entries
back. Compare `allocation_confirmed`, which is the opposite direction and does gate.

It does decide one thing: **a contended reading never overwrites one recorded as
clean.** More recent is not better when the newer number is known to include memory
that is not the model's, and the stored one was taken under conditions known to be
better. The same rule that stops a `FAILED` load from clobbering an `ok`
footprint, for the same reason: a measurement is GPU time already paid for and
nothing else deletes one. Only `contended: false` counts as clean; an entry without
the field claims nothing either way and is replaced as usual.

**A re-measure that disagrees is reported.** When a fresh reading of an existing
`(model, param-hash)` differs from the stored one by more than `max(0.25 GB, 2%)`,
the sweep names both numbers and the date of the old one. Same box, same flags, two
answers: at most one is right, and the higher one is the likelier contaminated. The
new value is still written (it is the more recent evidence), but never silently.
When the two differ by exactly the ratio of 2^30 to 10^9, the sweep says instead that
the stored figure was recorded in decimal GB (most likely by hand), since that is a
unit mismatch rather than two measurements disagreeing.

### 7.4 Host RAM (the second budget)

A combination that fits the GPU can still exhaust the box it runs on, and that
failure does not present as anything the plan reports: the host OOM killer picks the
largest RSS, which is a llama-server, and it reads as an unexplained upstream death.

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
So a combination leaning on GTT does spend host RAM that the host budget is checking.
It is not double-spent, because GTT pages are pinned and therefore already absent from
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
the cache term is `0` for a backend that holds no such cache, and the whole of
`host_gb` is `0` for a hand-set proxy entry (a fronted service llama-swap does not
start holds no host RAM of llama-swap's; whatever it uses is already inside
`host_baseline`).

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

**When it does not run.** The host dimension is optional throughout and is skipped,
with a stated reason, when the box cannot report host RAM at all or when any model in
the plan has no recorded `d_host`. A partial host sum is not a smaller answer, it is
a wrong one. `build` says so ("host RAM not budgeted: …") rather than leaving "no host
warnings" to be read as "the host was checked and is fine".

**The check, under the capacity router.** Host RAM is the `ram` pool (§3.2), sized
`host_budget - host_margin - host_baseline - aux_host - spill` (spill: §3.2), and each model uses its
`host_gb`; llama-swap then keeps every resident combination within it. The pool is
written only with `on_host_overflow` set to `exclude` or `error`: with `warn` the
host side is reported (`host_skipped` in `--json`) and does not bind.

**The check, under the matrix router.** Each emitted set is totalled as
`host_baseline + Σ members` and compared against `host_ceiling = host_budget -
host_margin`, mirroring the GPU arithmetic. `on_host_overflow` decides the outcome
(§1.1).

**What the matrix router reports.** Every over-ceiling set is broken into the terms
that decided it: the box `baseline`, the `measured` part (Σ `d_host`), the `caches`
(Σ declared or assumed `-cram`), how many `holders` that is across, and the heaviest
members by host cost. Alongside it, `host_over_shape` gives what the over sets have
in **common** - the range they span, a shared cache-holder count if they all have
one, and any model present in all of them (aux excluded, since it rides in
everything and so distinguishes nothing). With two hundred sets over, the shape is
the actionable part and a list of names is not.

**And it prescribes.** Everything in a set except its prompt caches is fixed, so the
largest `-cram` that set can afford is `(host_ceiling - fixed) / holders`, and the
largest uniform one that fixes the whole matrix is the tightest of those, rounded down
to a multiple of 256 MiB. The matrix router reports it (`host_cram_gb`), so the
warning names a value to set rather than a formula to apply.

Every cache holder counts, **including ones whose `-cram` is already declared**: a
declared cap is exactly as adjustable as an assumed one, and an operator who set one
and is still over the ceiling is precisely the person who needs the next value. Only a
set that is over with *no* cache holder at all is unfixable by `-cram`, because then
the overrun is in memory that was measured, and the tool says that rather than
suggesting a number that would not work.

**`-cram` is per entry, and should be sized per role. A uniform number is a floor.**
A uniform prescription prices every llama.cpp server the same; the servers are not
the same. An embedding or rerank server whose prompts run to a few thousand tokens
cannot fill 8 GiB no matter how long it runs, and holding the default there is pure
reservation. Drop those to a floor and the chat models get the difference:

```yaml
# aux servers: a floor, because they cannot fill more
"embed":   { cmd: "… --embedding -cram 512" }
"rerank":  { cmd: "… --reranking -cram 512" }
# chat models: the remainder, which is much larger
"chat-a":  { cmd: "… -cram 2560" }
```

Measured on the reference box: two aux servers pinned to 512 MiB freed 15 GiB of
assumption, and that is what let the LLMs run at 2560 rather than the 1792 the uniform
prescription named. Same ceiling, materially better outcome, purely from role
awareness.

The tool will not pick those values (it has no per-model prompt-length data), but it
re-plans against whatever you declare - so lower the cheap ones, rebuild, and see
what the rest can afford.

**Size them from the server's own history, not from the client's.** `GET
/api/metrics/activity` (the same endpoint `ROADMAP.md` wants for recency-derived evict
costs and for per-model cache sizing) returns `tokens.input_tokens` per request,
paginated, with `tokens.cache_tokens` beside it. That is what reached the server.
Client-side chat files are not: on the reference box they suggested prompts up to 89k
tokens for models whose largest in the same window was 178, because that workload was
idle. Two things about the data:

- **Segment by model.** A periodic health probe with 2-token prompts dominates the
  p50 and makes percentiles meaningless across the roster.
- **Read `cache_tokens` too.** On that box the long prompts that would have exceeded
  the cache arrived with `cache_tokens = 0` - they were not being served from it
  anyway, so sizing the cache to hold them buys nothing.

**Why `warn` and not `exclude` by default.** The GPU fit is a proof from
measurements; the host fit contains one declared term. Silently constraining the plan
on the strength of a stand-in for a flag the operator never set would be the wrong
trade. Naming it with the arithmetic is not, and `exclude` is one setting away.

### 7.4a Cheaper configurations already on disk

The store stacks one measurement per distinct set of memory flags (§2), so a model
re-measured after a context or batch change keeps both numbers. That makes the store
an answer to a question nothing was asking it: **this box has already measured what
this model costs configured differently.**

`build` reports it, under either router. For each model it names the cheapest *other*
footprint on record, when that saves at least 1 GB, with the memory tokens that differ
(`-c 131072` rather than `-c 524288 …`) and when it was measured. Sorted by saving,
largest first.

Two constraints keep it honest:

- Only **confirmed** entries qualify. Offering an unconfirmed number as a smaller
  alternative would advertise a figure that may be a mid-load plateau (§7.2).
- It is **reported, never acted on**. A smaller footprint is almost always a smaller
  context or batch, which is a trade the operator makes and the tool cannot. What the
  tool can say is that the trade has a measured price on this box rather than a
  guessed one.

### 7.5 Co-residency validation (does the sum hold?)

Every footprint is measured **alone** and then summed. `validate` is the only step
that tests whether that sum holds on a given box: it loads one combination for real
and compares the settled occupancy against the prediction.

It takes the **tightest** combination the matrix knapsack finds that names more than
one loadable model, under either router (the knapsack runs on the same footprints the
capacity plan uses). That is the binding claim, everything smaller is implied by it,
and loading it is not a risk the operator is not already taking, because llama-swap
will load exactly that combination on demand. A single-model combination proves
nothing about additivity.

`--set <name>` tests a named matrix set instead (the names `build` prints under
`router = "matrix"`). "Implied by" is an argument about footprints, and an operator
with a specific worry (a diffusion server that allocates transiently, a combination
that failed once) should be able to put that exact combination on the device rather
than argue about it. The result overwrites `additivity_check` either way; the record
names the `combo` it tested, so which claim it is evidence for is never in doubt.

The result goes to `_box.json` as `additivity_check`, with `error = measured -
predicted`:

- **Positive is the dangerous sign.** The models together hold more than their solo
  footprints predicted (allocator fragmentation, a shared buffer, a per-process
  driver reservation), so *every* combination sits closer to the ceiling than the
  plan says. It is reported against `margin`, which is the slack that has to absorb
  it, and flagged when it does not.
- **Negative is free headroom.** They share something; the plan is conservative.

`build` reads the recorded check back: an error the `margin` does not absorb is a
warning, because it means a planned combination may not fit, and a box that has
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

- **A member missing.** llama-swap has to hold every member resident together, so run
  it after `build --apply`: under the matrix router the live config has to declare the
  combination, and under the capacity router the members have to fit its pools
  together (they do, unless per-model rounding up, §3.2, tips a combination sitting
  right at the ceiling over the `gpu` pool). Every member also has to finish
  allocating, on the same evidence §7.2 demands of a solo measurement. Failing either
  puts the id in `absent`. A missing member makes the total look small, and small
  reads as "additive, plenty of headroom", which is the reassuring direction and the
  wrong one.
- **A member too many.** Anything resident that the combination did not name goes in
  `intruders` (§7.3's contamination, seen from the other side). Its memory is in the
  reading, so the error comes out too high, and a too-high error is the one that tells
  an operator to shrink their plan. A false alarm on the safety-critical output is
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
- `GET /upstream/<id>/metrics` and `GET /logs/stream/upstream` - a Gufo server's
  reserved state pool, from the `gufo_shared_state_bytes` gauge, else its
  `load_completed` log line (§2).
- `GET /v1/models` - the served roster, for explaining a failed load and as
  `apply`'s liveness check (§9). (`unlisted` models are hidden from it but still
  requestable, which is why the worklist comes from the `models:` map instead.)
- `GET /api/version` - the running release (`v286` reads as 286), checked by
  `apply` against what the router needs (§9). A development build without a release
  number reads as unknown.

## 9. `build --apply`: writing the config

`build --apply` is the only path that writes llama-swap's `config.yaml` (there is no
standalone `apply` verb), and it writes no other file except the backup.

**What it writes.** Exactly the generated parts of §3: the `routing.router` subtree
with its marker, and under the capacity router each model stanza's marker,
`capacities` and `evict_cost`, written as the stanza's last keys; under the matrix
router no stanza carries generated keys, so any previously generated ones are
removed. A legacy top-level `matrix:` / `groups:` is removed in the same write
(§3.1). An existing `routing.router` is replaced, whether or not it carries the
marker. Only `models:` entries receive keys, never selectors or aliases.

**By YAML structure, preserving every other byte.** The edit works on the text by
YAML structure (indentation, keys, block scalars, multi-line flow nodes), never by
line heuristics, so comments, blank lines, quoting, key order, line endings (LF or
CRLF), a missing final newline, and the other top-level blocks (`macros`, `profiles`,
`peers`, `selectors`, …) are untouched. Applying twice is byte-identical. A generated
block an operator moved within its stanza is replaced where it is.

**It refuses rather than guess**, and writes nothing, when:

- the config is not valid YAML, or holds more than one YAML document;
- an indentation contains a tab;
- the top-level `routing:` or `models:` is not a block mapping;
- a stanza that needs generated keys is not a block mapping (flow style, or an alias
  `*name`), or is empty;
- a stanza carries a hand-written `capacities:` or `evict_cost:` outside the
  generated block (remove it: the policy writes these keys);
- a generated block sits at a different indent from its stanza's keys;
- **verification fails.** The edited text is parsed and compared, value for value,
  with the original, with the generated parts (and any removed legacy block)
  stripped from both sides; they must be equal, the generated keys must carry exactly
  the planned values, and no other stanza may carry one. This is what catches, for
  example, two stanzas sharing one anchored node, where adding keys to one would
  change the other.

**Sequence.**

1. Read the config and compute the edited text (every refusal above happens here).
2. Read the running llama-swap's version from `GET /api/version`. Older than the
   router needs (v267 for capacity, v244 for matrix): **refuse**, naming both
   versions. Unreadable (an old build without the route, one that requires an
   operator sign-in, or llama-swap down): warn and continue.
3. Write the backup `config.yaml.pre-matrix.bak` (the config's path plus
   `.pre-matrix.bak`; each apply replaces the previous backup).
4. Write the config **in place**: the same file is truncated and rewritten, so a bind
   mount or a watcher on the inode keeps seeing it. llama-swap's `-watch-config`
   hot-reloads it.
5. Unless `--no-verify`: a **liveness check**. Ping `GET /v1/models` right after the
   write; if llama-swap does not answer, the write stands and is reported unverified.
   Otherwise wait 3 s for `-watch-config` to reload and ping again: a 200 is
   `verified`; anything else writes the original text back (the backup's content)
   and fails.

Liveness is not proof the new routing loaded: llama-swap keeps its old config when it
rejects a new one, and still answers. Its log is the check, and under the capacity
router an eviction prints the `capacity: model=… evict=…` line (§3.2). The check loads
no model and touches no GPU; testing that a combination co-resides on the device is
`validate` (§7.5).

## 10. `drift`

`drift` is read-only: it compares the routing in the live config with what a fresh
`build` would write.

Both sides are reduced to flat `path = value` entries:

- `routing.router.*` - the router subtree, whether or not it carries the marker
  (`use`, pools, matrix sets and costs);
- `models.<id>.capacities.<pool>` and `models.<id>.evict_cost` - on every stanza
  that carries them;
- `matrix.*` - a legacy top-level `matrix:`, which a fresh build never contains.

Mappings nest with `.`, sequences with `[index]`, and each scalar is compared as
text. **Comments take no part**, so the figures in a generated header (the baseline,
the host totals), which move with the box between builds, cannot make an unchanged
plan read as drifted. Every entry that differs is listed in path order: `path: live
-> fresh` for a changed value, `+ path: fresh` for an entry only the fresh build has,
`- path: live` for one only the live config has. The human output shows the first 40
and says how many more `--json` lists.

A live config with no `routing.router` and no legacy `matrix:` is reported as
carrying no generated routing. A legacy `matrix:` is named, since the next apply
removes it. A count per section (`routing.router`, `models` with the number of
stanzas, `legacy matrix`) heads the list, and additions and changes are listed before
legacy removals. Models planned alone (capacity) or excluded (matrix), and
unconfirmed footprints, are counted below the comparison.

**Uncharged models.** When the live router is capacity, every `models:` stanza without
a `capacities` key is named (`uncharged`): llama-swap reads an omitted usage as zero
and its `-validate` accepts the stanza, so such a model loads beside anything. It also
counts as drift, since a fresh build charges it.

**Exit status.** `drift` exits 0 in sync or not, and 1 on an error. With `--check` it
exits 2 when the live routing is not in sync (no measurements counts as not in sync).

## 11. `--json` shapes

With `--json`, every verb prints one JSON document on stdout and its human notes go
to stderr. A fatal error under `--json` is `{"error": "…"}`. With no measurements,
`drift` prints `{"status": "no-measurements"}`.

**`build`**, `router = "capacity"`:

```json
{"router": "capacity", "budget": 111.5, "ceiling": 107.5,
 "pools": {"gpu": 107970, "ram": 22650, "models": 6, "group_images": 1},
 "models": {"<id>": {"capacities": {"gpu": 71394, "ram": 4332, "models": 1, "group_images": 0},
                     "evict_cost": 31, "basis": "measured"}},
 "aux": ["…"], "aux_gpu_gb": 1.9, "aux_host_gb": 0.76, "gtt_spill_gb": 11.5,
 "alone": [], "unconfirmed": [], "host_ceiling": 26.97, "host_skipped": null,
 "cheaper": [], "warnings": []}
```

`basis` is `aux`, `measured`, `hand-set` or `alone` (§3.2). `host_ceiling` is set
and `host_skipped` is `null` exactly when there is a `ram` pool.

**`build`**, `router = "matrix"`:

```json
{"router": "matrix", "budget": 111.5, "ceiling": 107.5,
 "packs": 11, "heavies": 0, "sets": 17, "excluded": [], "unconfirmed": [],
 "host_ceiling": 26.97, "host_over": [], "host_over_shape": null, "host_cram_gb": null,
 "caps": null, "cheaper": [], "warnings": []}
```

`packs`, `heavies` and `sets` are counts. `host_ceiling` is `null` when the host was
not checked; `host_over` breaks each over-ceiling set into its terms and
`host_over_shape` says what they share (§7.4); `host_cram_gb` is the uniform `-cram`
that would clear them, `null` with a non-empty `host_over` meaning no `-cram` can;
`caps` is the caps in force and how close the sets came, `null` when neither is set.

**`build --apply`:**

```json
{"applied": true, "router": "capacity", "backup": "config.yaml.pre-matrix.bak",
 "verified": true, "note": "…", "llama_swap_version": 286, "removed_legacy": ["matrix"],
 "models": 18, "sets": 0, "unconfirmed": []}
```

`models` counts the stanzas given generated keys (capacity) and `sets` the declared
sets (matrix); the other is 0. `llama_swap_version` is `null` when it could not be
read.

**`build --out FILE`:** `{"wrote": "FILE", "router": "capacity", "models": 18, "sets": 0}`.

**`drift`:**

```json
{"in_sync": false, "router": "capacity", "has_routing": true, "legacy_matrix": false,
 "changes": [{"path": "models.chat-a.capacities.gpu", "live": "71394", "fresh": "71400"}],
 "uncharged": [], "excluded": [], "unconfirmed": []}
```

`changes` lists **every** differing entry; `live` is `null` for an addition and
`fresh` for a removal. `has_routing` is whether the live config carries any
`routing.router` entry, `legacy_matrix` whether it carries a top-level `matrix:`.
`excluded` is the models planned alone (capacity) or left out (matrix).

## 12. Version & compatibility

- **The capacity router (default) needs llama-swap v267+**; the matrix router needs
  **v244+** (the `routing.router` form, with the matrix solved symbolically). `apply`
  checks the running version (§9).
- **The serving cross-check is sharper on v251+**, where `GET /running` reports each
  model's launched `cmd` (§7.1). Below that it falls back to comparing context
  through `/props`, which no image or STT backend answers, so those stay
  `unverified_serving`.
- **Full model ids in matrix sets require v243+**; older matrix builds may need
  `vars`.
- llama-swap iterates quickly on its routers: treat the tested version range as part
  of the contract, and pin and test against a known version.

## 13. Not in the schema (explicitly)

- No per-model hand-written footprints in `llama-matrix.toml` - footprints live
  only in the `measurements/` store, only from a real measurement (a `tts-proxy`
  store entry is the one hand-set exception, §6).
- No hand-written `capacities` / `evict_cost` in a model stanza: those keys are the
  policy's (§9).
- No legacy top-level `matrix:` or `groups:` output - both routers are written under
  `routing.router`.
- No idle-TTL policy management - residency is demand-driven through llama-swap's
  router; TTLs are the operator's concern in `config.yaml`.
