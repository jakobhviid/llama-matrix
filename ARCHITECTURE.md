# ARCHITECTURE.md - how llama-matrix is built

The model behind the tool: what it reads, what it computes, what it writes, and
how the pieces fit. Read `PRINCIPLES.md` first for *why*; this is *how*. Compiled
into `--llm`.

---

## 0. The one-paragraph version

llama-swap can keep several models resident at once, and its routers decide which
to evict when a request needs room, but it cannot **measure** what a model costs.
llama-matrix **measures** each model's real memory footprint on your box (one model
at a time, from the GPU sensor), then **builds** llama-swap routing from those
numbers so that llama-swap keeps as many models resident together as fit, and never
more than fit. By default that is llama-swap's capacity router: pools sized from
the budget, and each model's usage of them. The deprecated matrix router (declared
co-residency sets) is still planned on request. `build --apply` writes the result
into llama-swap's `config.yaml` by YAML structure, touching nothing else. Two
phases: `measure` (GPU-touching, stateful, joined there by `validate`) and `build`
(pure). A small config file (`llama-matrix.toml`) holds policy.

---

## 1. The memory model

### 1.1 Pools and the budget triple

A GPU exposes one or more memory pools. Common shapes:

- **Discrete GPU** - a single VRAM pool (NVIDIA, read through `nvidia-smi` and
  summed across the visible GPUs).
- **Unified-memory APU** - a VRAM carve-out plus a GPU-accessible system-RAM pool
  (on AMD `amdgpu` sysfs: `mem_info_vram_*` + `mem_info_gtt_*`). Models spill from
  the first into the second, so occupancy is tracked as **one number** (the sum).
- **Apple Silicon**: one unified-memory pool shared by CPU and GPU (Metal). A model
  (llama.cpp Metal or MLX) allocates from it, so occupancy is the GPU's in-use
  unified memory (the `ioreg` `IOAccelerator` "In use system memory" counter) and
  total is `hw.memsize`. The GPU shares the pool with the OS, so reserve headroom
  with `budget`/`margin` rather than planning against the full total.

Three distinct quantities drive every fit decision:

| value | meaning | source |
|---|---|---|
| **detected total** | the physical pool the GPU exposes | runtime probe (informational) |
| **budget** | how much of the pool llama-matrix may plan against - a hard user reservation | config / CLI / defaults to detected total |
| **margin** | fragmentation + compute-buffer slack *inside* the budget | config (default 4 GB) |

`ceiling = budget − margin`. A 96 GB card where you want to keep 46 GB for other
apps is simply `budget = 50` → `ceiling = 46`.

**Budget resolution order:** `--budget/--vram N` → `budget` in `llama-matrix.toml`
→ auto-detected total → **hard error** (never a silent guess).

### 1.2 Units and the footprint

Every GB in the tool is a **GiB** (2^30 bytes), because that is what the sensors
read. A model's footprint is `d_total`: occupancy with the model loaded and settled,
minus the empty-pool reading taken immediately before it loaded. The box's
`baseline` (the lowest empty-pool reading of the sweep) is the always-resident
floor every plan sits on. The capacity router's pools are whole **MiB**, converted
at 1024 MiB per GB (SPEC §3.2).

A **Gufo** server (`gufo serve <task>`) is the one backend whose load is not its
ceiling: it reserves a shared state pool when it loads and maps it only as sessions
fill. Its footprint is therefore `d_total = load + pool`, with the load kept as
`load_total` and the pool read from the server's `gufo_shared_state_bytes` gauge or,
failing that, from the `load_completed` line in llama-swap's upstream log
(`pool_source`). A pool that cannot be read leaves the reading unconfirmed rather
than optimistic (SPEC §2).

### 1.3 The host side

The GPU is not the only budget. A model also costs host RAM: what its process
dirtied by the time it was serving (`d_host`, measured the same way as the GPU
delta, from `total - available`), plus its host prompt cache, which fills with use
rather than at load and is therefore **declared** rather than measured: llama.cpp's
`-cram`, a Gufo LLM's `--cache-ram-bytes`, or `host_cache_gb` where the command
states neither. So `host_gb = d_host + cache`, against `host_budget − host_margin −
host_baseline`.

The two are not the same kind of number: the GPU side is a proof from measurements,
while the host side holds one declared term. So by default the host side reports
rather than decides (`on_host_overflow = "warn"`), and it is skipped outright, with
a stated reason, where the box or the store cannot supply it: a partial host sum is
not a smaller answer but a wrong one (SPEC §7.4).

### 1.4 The platform abstraction

A `GpuMemory` trait exposes `total_gb()` and `used_gb()` (summed across pools), an
optional VRAM/GTT split, and a human label. Backends implement it per platform; the
rest of the tool is platform-agnostic. It ships **AMD sysfs**, **NVIDIA**, and
**Apple Silicon** (Metal unified memory) backends, auto-selected by probing for each
in turn; host RAM comes from `/proc/meminfo` (`MemAvailable`) or, on macOS,
`hw.memsize` and `vm_stat`. When no GPU backend is available, `measure` cannot run,
but `build` still works entirely from a supplied budget + an existing measurement
store - the pure half never needs a sensor.

---

## 2. The two phases

```
            llama-swap config.yaml (roster + cmds)          llama-matrix.toml (policy)
                         │                                          │
          ┌──────────────┴─────────────┐                            │
          ▼                            ▼                            ▼
   measure  (GPU)              build  (pure) ───────────────────────────────────────┐
   load each model alone,      build::resolve_footprints                            │
   read the settled delta        (store + config + policy → footprints, budget,     │
          │                       host, evidence notes)                             │
          ▼                            │                                            │
    measurements/ ─────────────────────┘                                            │
    (per model, per box)               ▼                                            │
                         capacity::plan_capacity  |  build::plan_matrix             │
                           (router = "capacity")     (router = "matrix")            │
                                       ▼                                            │
                         render: the routing.router subtree (+ per-model lines)     │
                                       ▼                                            │
                         yaml_edit::apply_generated (structural edit, verified)     │
                                       ▼                                            │
                         apply: version gate → backup → in-place write → liveness ──┘
                                       ▼
                                  config.yaml
```

`plan::Planned` holds whichever plan the policy names, so `build`, `apply` and
`drift` never branch on the router themselves.

### 2.1 Phase 1 - measure

A full sweep loads every model in turn and can run for the better part of an hour,
most of it inside one wait for `ready`. `sweep` therefore takes a progress callback
and reports each model as it starts and finishes; the core never prints (the CLI puts
those lines on stderr, so a `--json` pipe stays clean - Principle 9).

A miss under the model's own id is not always work: a rename orphans a measurement
file, and the store is checked for the same param-hash under an id the config has
dropped before anything is loaded (SPEC §2).

For each model in the config worklist:

1. Unload everything (`POST /api/models/unload`; `GET /unload` is a legacy
   fallback), wait for `/running` to go empty, then wait for occupancy itself to
   settle - the proxy's bookkeeping is not the device's occupancy. The settled
   reading is **this model's** baseline, so a pool that failed to clear shortens one
   delta visibly rather than every delta silently (SPEC §7.3).
2. Trigger the model to load via its type's endpoint, on its own thread so the load
   is in flight while `/running` is polled. A Gufo server is triggered by its own
   task (a TTS server through the first voice `/v1/audio/voices` lists, a decision
   server through `/upstream/<id>/v1/systemone`).
3. Poll `/running` until the model's state is `ready` - the only go signal.
   `starting` means wait; `stopping`/`stopped`/`shutdown` mean do-not-sample (a
   tearing-down model's reading is meaningless).
4. **Cross-check** that the server which just loaded is running the command we
   hashed: llama-swap serves whatever config *it* last reloaded, which is not
   necessarily the file we parsed. `/running` carries the command llama-swap
   launched, and that is compared on its memory tokens; where it is absent, the
   served command is inferred from the loaded server's own `/props` through the
   `/upstream/<id>/` route. A mismatch records nothing and fails the model; where
   neither source can decide, the model is measured and reported as unverified
   (SPEC §7.1).
5. **Await the trigger.** `ready` means the upstream answers HTTP, which for a
   lazily-allocating backend is long before its weights are resident: sd-server
   allocates when a generation runs, so the trigger's own completion is the
   allocation signal. A 2xx means the allocating work finished; a non-2xx or a
   transport failure records `FAILED` naming the status (the model may be half
   loaded); overrunning the budget records the reading as **unconfirmed**. A Gufo
   server allocates at load, so any HTTP answer from it counts. Occupancy is sampled
   throughout for its peak (SPEC §7.2).
6. **Stabilize**: sample occupancy until three consecutive readings are within a
   small epsilon (KV and compute buffers finish allocating *after* `ready`). Still
   moving when sampling stops is also recorded as unconfirmed, rather than returned
   as though it had settled. A Gufo server's reserved pool is then added (§1.2).
7. **Check who else is in the pool.** A model that *arrived* during the window put
   its memory in this delta, which is recorded as `contended`; one that *left* was
   subtracted from the reading and is not in it, which makes the delta short and
   fails the model outright. The two are not the same risk (SPEC §7.3).
8. Record the delta over this model's baseline and the load time, plus the VRAM/GTT
   split when the backend separates pools (AMD sysfs; a unified or single-pool
   device omits it rather than recording zeros), the host-RAM delta, the allocation
   peak, whether allocation and serving were confirmed, and the total size of the
   weight files the command names.

The pool is cleared at the top of the *next* model's window rather than at the end of
this one, so the unload and the baseline reading it has to precede cannot drift apart;
a final clear leaves the box as the sweep found it.

Whether those solo deltas **sum** is a separate question, and a separate verb: see
§7.

Guards: a **pid lockfile** (two concurrent sweeps share the unload primitive and
corrupt each other's readings); a **pre-check** that the weight file exists (a
missing file exits the loader instantly - skip it with a clear message rather than
burning the load timeout); **failure classification** (missing-file vs timeout
vs premature-exit) so a broken model is recorded, not retried forever; **no request
outliving its model** (the trigger is awaited, or waited out, before the sweep moves
on, so one model's generation can never allocate during the next model's sampling
window); the **weights-on-disk floor** (a fully offloaded model cannot hold much
less than its weights, so a footprint below 0.90 of the total size of the weight files
its command names is flagged - a warning, since partial offload legitimately sits
lower, and not applied to a Gufo task server, which keeps part of its weights off
the GPU); and the **unit check** (a re-measure that differs from the stored figure by
exactly 2^30/10^9 is named as a figure recorded in decimal GB, not as a disagreement).

An **unconfirmed footprint is a cache miss**: `measure` re-measures it rather than
reporting `cached`. That is what makes the incremental cache safe to trust, and it needs
no operator judgement about which entries to distrust. A store holding no confirmations
re-measures in full; a store holding them re-measures only what is suspect.

### 2.2 Phase 2 - build

Pure. `build::resolve_footprints` reads the `measurements/` store, the config and
the policy once, and produces what both routers plan from: each model's footprint
and host cost, the budget, baseline and host budget, and the evidence notes
(unmeasured, unconfirmed, contended, below the weights floor, hand-set, cheaper
configurations on disk, never validated). Then `plan_capacity` or `plan_matrix`
turns that into a plan (§5, §6), which `build` prints (stdout), writes (`--out
FILE`) or applies (`--apply`, §8). No GPU, safe to run anytime.

---

## 3. Reading the roster (the anti-drift core)

Both phases derive the model worklist **from the config itself** - never a
hand-kept list, which silently drifts. A shared parsing core is the single source of
truth:

- **Parse** the llama-swap `config.yaml` (`models:` map) into per-model records.
- **Expand macros first.** llama-swap supports a global `macros:` map, `${macro}`
  references, and reserved `${PORT}`/`${PID}`/`${MODEL_ID}`/`${env.VAR}`
  substitutions inside `cmd`. Everything below runs on the **expanded** command -
  deriving type/file/hash from an unexpanded `${…}` is a bug (a macro-free config
  expands to itself, so this is always safe).
- **`cmd`** - the launch command (folded/literal YAML scalar → one line), expanded.
- **type** - derived from the command, not a hardcoded id-set: `gufo serve <task>`
  by its task, an image server binary → `image`, a whisper binary → `stt`,
  `--reranking` → `rerank`, `--embedding` → `embed`, else `llm`. (See `SPEC.md` §6
  for the exact table.)
- **primary file** - the weight path (`-m` / `--model` / `--diffusion-model` / …),
  for existence checks and pruning.
- **param-hash** - the footprint key (§3.1).
- **path mapping** - when llama-swap runs in a container, the paths in `cmd` are
  container paths; a configurable `[paths]` map resolves them to host paths (an
  identity map when llama-swap runs natively).
- **Exclusions & tolerance** - skip hand-set proxy entries and llama-swap
  **selectors / virtual model ids** (entries with no `cmd`) from the measure
  worklist; ignore unknown model-level keys (`cmdStop`, `unloadTimeout`,
  `capabilities`, …) rather than failing on them.

### 3.1 The param-hash & the multi-measurement store

A model can have several footprints over its life (a re-quant, a context or
parallelism change). Each is stored under a **param-hash** = a hash of the launch
command reduced to only its footprint-affecting tokens (a conservative allowlist
of known-irrelevant flags - host/port, reasoning toggle, chat template, sampler
knobs, etc. - is stripped; everything else is hashed). Consequences:

- Flip a non-memory flag (e.g. reasoning off) → same hash → instant cache hit.
- Change `-c`/`-np`/quant → new hash → a new measurement is **added** alongside the
  old one. Revert later → the old hash hits instantly. Nothing is thrown away.
- The strip-list is deliberately conservative: an unlisted-but-irrelevant flag
  causes a harmless extra measure, never a wrong reuse (Principle #6).
- Lookup is by **exact hash, and a miss is a miss**: an entry stored under another
  hash was measured under different memory flags, so reusing it would be the wrong
  cache hit Principle #6 forbids. The one carve-out is a `tts-proxy` entry, which is
  keyed by hand because it is never measured (SPEC §2 consumer rule).

**Storage.** The cache is a `measurements/` directory beside `llama-matrix.toml` -
**one JSON file per model** (`<model-id>.json`, holding that model's param-hash-keyed
measurement map) plus a reserved `_box.json` for the box-level values (baseline,
detected total, host total and baseline, additivity check) that have no per-model
home. Per-model files avoid a single hand-edited blob, are cheap, and are **retained
indefinitely** - a model removed from the config keeps its file, so re-adding it hits
the cache. Pruning is **explicit only** (`llama-matrix prune`).

**Why here, not beside the weights.** A footprint is a property of *(model, box)*,
not of the model alone - the same weights on a different GPU measure differently. A
sidecar next to the weights would carry a box-specific number across box boundaries
(and often the weights dir is a read-only mount). Keeping the store in the
config folder scopes it correctly to the box that measured it, alongside the
box-level baseline/budget it belongs with.

---

## 4. Planning: what both routers share

### 4.1 Units: variant-collapse → logical models

The capacity plan charges **each model id** its own footprint: llama-swap loads ids,
and pools add up whatever is loaded. The matrix plan works on **logical models**:
config entries that point at the **same weight file** collapse into one unit - a
`-nothink` twin, or an alias differing only in sampler flags - emitted as a `(a | b)`
alternation and sized by its largest member, because a declared set has to be safe
for whichever one llama-swap loads.

The key is the weight path, so **different quant files do not collapse** - they are
different weights, and nothing physical stops a box holding both. Each is an
independent unit at its own measured footprint.

Making *distinct* models mutually exclusive is what `[groups]` is for, and it applies
to **any** model type, images included: that is how "one diffusion server at a time"
is said. Under the capacity router a group is a pool of 1 that each member uses 1 of,
so exactly one member is resident and it costs only its own footprint. Under the
matrix router it is one `(a | b | c)` alternation sized by its largest member. A
group applies whenever it is declared; there is no switch, because a hand-written
table that quietly does nothing is the failure this tool has already been bitten by
once.

### 4.2 Roles

- **aux** - small, always-useful service models (embeddings, rerank, STT, TTS, and a
  TTS proxy). They **ride along** with everything: their cost is reserved up front, so
  a request for one never evicts an LLM. Under the capacity router their total comes
  out of the `gpu` and `ram` pools and they use 0 of every pool; under the matrix
  router they are `+aux` in every set, taking a model slot. Type-derived by default,
  overridable in `[roles]`. A `decision` server is not aux by type: it is an LLM in
  size, so it competes for room as one.

  **A non-empty `[roles]` list replaces the derivation rather than adding to it**, and
  that is the point of the table. Riding along is not free: aux is reserved
  permanently, so a large but rarely-used embed or rerank model taxes the whole plan
  for a cold load nobody is waiting on. Type derivation sweeps in anything carrying
  `--embedding` or `--reranking`, which is right for a small always-on service and
  wrong for a big occasional one, so an operator has to be able to take a model *out*
  of the pool. An additive table could only ever put models in. Measured on the
  reference box, demoting two 4B RAG models from a 16 GB aux pool: 15.0 GB reserved
  and 90 packs became 1.9 GB and 205 packs, three co-resident LLMs became five.

  The cost of demoting a model is the one to accept knowingly: a request for it can
  evict an LLM and vice versa, paying that model's cold load. Demote only models
  whose reload you are willing to wait for.
- **images** - under the matrix router, image models form a single co-resident pool
  joined with `&` (any subset valid), and fill the room the LLM knapsack leaves
  (§6.2). The capacity router treats them as ordinary models.
- **llm** - everything else: the models the plan combines.

### 4.3 The fit predicate

```
fits(models) := baseline + Σ d_total[m] + aux_gpu ≤ ceiling      # aux always reserved
```

Both routers enforce exactly this, in different ways:

- **Capacity** rearranges it into a pool: `gpu = ceiling − baseline − aux_gpu`, and
  each non-aux model uses its `d_total`. llama-swap then admits **any** combination
  whose usages sum within the pool, so nothing has to be enumerated (§5).
- **Matrix** enumerates combinations and declares them. Because llama-swap treats
  *any subset of a declared set as valid*, declaring only the **maximal** fitting
  combinations is sufficient - a declared `{a,b}` also licenses `{a}` and `{b}`
  alone (§6.1).

The cardinality caps (`max_models_per_set`, `max_cache_holders_per_set`) are the same
kind of bound in a different unit: under capacity, pools `models` and `caches`; under
matrix, slots the knapsack counts (SPEC §1.4).

### 4.4 The host fit

```
host(models) := host_baseline + Σ host_gb[m] + aux_host ≤ host_budget − host_margin
host_gb[m]   := d_host[m] + (declared -cram / --cache-ram-bytes, else host_cache_gb)
```

Under capacity this is the `ram` pool, written only when `on_host_overflow` asks it
to bind (`exclude` or `error`). Under matrix each emitted set is totalled a second
time against it, and `on_host_overflow` decides: name the set with its arithmetic,
leave it out, or refuse; the matrix plan also says what the over sets share and
which uniform `-cram` would clear them (SPEC §7.4). In both, one model without a
recorded `d_host` turns the host side off for the whole plan, with the reason.

### 4.5 Footprints that are not evidence

A measurement carries whether the allocation it describes was confirmed to have
finished (§2.1, SPEC §7.2). `build` cannot re-derive that - the number looks the same
either way - so it is read from the store and turned into policy by `on_unconfirmed`:

- **`warn`** (default) plans with the footprint and names the models; the matrix plan
  also names the **declared sets that depend on them**, because "these combinations
  may not fit" is the risk, and since aux rides along in every set, one unconfirmed
  aux model puts the whole matrix on that list.
- **`exclude`** treats the model as unmeasured, a safe under-declaration: the capacity
  plan charges it every pool in full, so it runs alone; the matrix plan leaves it out,
  the same treatment an unmeasurable model gets (Principle #2).
- **`error`** refuses to build until the store has been re-measured.

An unmeasured model is never free. The capacity plan charges it every pool in full
("alone"): llama-swap still serves it, but only by itself. The same applies to a
model whose measured footprint exceeds a pool, with a warning naming the pool.

The weights-on-disk floor is re-checked here too, from the stored `weights_gb`, so a
suspiciously small footprint is surfaced at the moment a plan is generated from it and
not only in the sweep that recorded it. It reads the stored figure rather than the files,
which is what lets a plan be built off-box from a copied store; keeping the store
authoritative is why `measure` is the component that re-stats and corrects it (SPEC §7.2).

### 4.6 The invariants every build asserts

- **Capacity:** every usage is rounded **up** to a whole MiB and every pool **down**,
  so rounding only makes the plan more conservative; an empty `gpu` pool is an error,
  not a plan.
- **Matrix:** for **every** emitted set, `baseline + Σ(members at max quant) + aux_cost
  ≤ ceiling`, and each set's slot counts are re-derived from its expression and
  checked against the caps. A violation means the generator is unsafe - the build
  fails rather than emit it.

### 4.7 Eviction costs: which model llama-swap keeps

Fitting decides what *may* co-reside; eviction cost decides what survives when a
request needs room. Both routers choose what to evict by the summed cost of the
running models they would evict (the capacity router among eviction plans that fit
its pools, the matrix router among declared sets), so a cost is a **keep** weight.
Costs choose among plans that already fit; the fit predicate never sees them.

The load-bearing consequence is that a *uniform* cost turns that comparison into a
body count, and small models are numerous. On a roster of two chat models plus four
image servers, keeping the chat pair evicts four bodies while keeping the image
servers evicts one, so llama-swap drops the model in active use and the pair
thrashes on every alternating request, paying a full reload each time, while image
servers nothing has touched for hours stay resident.

So the costs are **tiered by model type**, ordered by what it costs to get each one
serving again: `tts-proxy` < `stt`, `tts` < `embed` < `rerank`, `decision` < `image` <
`llm`, with the `llm` tier derived as `Σ image costs + 1` (floored at 20). Three
properties are deliberate:

- **Type, not role.** The tier follows what a model *is*, not which `[roles]` pool it
  rides in, so a `[roles]` list that demotes an embedding model out of `aux` does not
  price its two-second reload like a hundred-second one.
- **Ordered by reload cost, but not proportional to it.** The ordering comes from
  measurement (reload to `ready` on the reference box: proxy instant, whisper and an
  embedder ~2 s, a reranker ~8 s, LLMs 10-100 s), with `image` placed above the
  service tiers because `ready` for a diffusion server arrives long before it
  allocates and the first generation after a reload pays for it. It is deliberately
  *not* proportional: a cost proportional to reload seconds makes the largest model
  the cheapest thing to keep, so it never leaves however long it sits idle. See
  `ROADMAP.md`'s *evict_cost from recency* for the worked example and the fix (recency
  times latency, not latency).
- **Scaled to the image models, not to a constant.** The guarantee wanted is "keeping
  a second conversational model beats keeping every idle image server", which is a
  fact about how many there are. A constant would hold for four image servers and
  fail for twelve.

A house model is one `[evict_costs.models]` line: a high cost makes it the last thing
evicted, only when nothing cheaper frees enough room.

Every model is written with a cost, not only the non-default tiers, so the output
reads as a statement of policy. The operator overrides both the tiers and individual
ids in `[evict_costs]` (`SPEC.md` §1.3).

What this **cannot** express is recency. Static weights rank types; they cannot say
"the one I used 30 seconds ago", so a model untouched for hours is priced exactly as it
was when it was hot and two same-tier models that do not fit together still alternate.
That is `ROADMAP.md`'s *evict_cost from recency*.

---

## 5. The capacity plan (default)

`capacity::plan_capacity` maps the plan onto llama-swap's capacity router:

| llama-matrix | capacity router |
|---|---|
| GPU ceiling | pool `gpu` = `budget − margin − baseline − aux_gpu`, MiB |
| host ceiling | pool `ram` = `host_budget − host_margin − host_baseline − aux_host − spill`, MiB (with `on_host_overflow` `exclude` or `error`) |
| GTT spill | `spill` = `max(0, ceiling − vram_total)`: on a pool that spans VRAM and GTT, what a full `gpu` pool takes from host RAM, which no solo host reading contains |
| aux ride-along | aux use 0 of every pool; their total is reserved up front |
| `[groups]` entry | pool `group_<name>` of 1, each non-aux member uses 1 |
| `max_models_per_set` | pool `models`, each non-aux model uses 1 |
| `max_cache_holders_per_set` | pool `caches`, each non-aux cache holder uses 1 |
| eviction tiers + `[evict_costs.models]` | each model's `evict_cost` |

Each model in the config gets one `capacities` line naming every pool and one
`evict_cost` line, with a basis (`aux`, `measured`, `hand-set`, `alone`) that the
preview prints beside its id. The exact contract is SPEC §3.2.

### 5.1 Why it is the default

- **llama-swap moved routing to `routing.router`**, with the capacity router beside
  the matrix one. Writing there is what a current llama-swap reads, and the legacy
  top-level `matrix:` cannot coexist with it.
- **Nothing is enumerated.** Pools and per-model usages are linear constraints, so
  the output is one line per model and one per pool, and it grows with the roster,
  not with the number of combinations. llama-swap admits *every* combination that
  fits, where a matrix admits only the combinations it lists: the matrix plan is
  bounded by its enumeration (1024 packs, 64 image choices beside one base) and has to
  under-declare past it. A change to one footprint changes one line.
- **A group costs only the member that is loaded.** An alternation is sized by its
  largest member in every set it joins; a pool of 1 lets a small image server sit
  beside a large LLM whenever their footprints fit, whichever group member it is.
- **llama-swap's own selection fits the eviction tiers.** As read from its source, the
  capacity router never evicts a model that is serving (the request queues until the
  model drains); among the eviction plans that fit, it takes the lowest summed
  `evict_cost`, then the fewest evictions, then sorted ids. That is the objective the
  tiers in §4.7 were designed for.

Two properties of llama-swap's side are worth knowing. The search is **bounded**
(100k nodes from a greedy seed), so on a very wide roster the eviction plan is a
good one rather than provably the cheapest. And it logs `capacity: model=… evict=…
pools=… search_nodes=… search_limited=…` **only when it evicts**: that line is the
evidence the capacity routing is live, which a liveness ping cannot give (§8.2).
`capacities` is per model only, so the keys live in each model's stanza in the same
file, which is why the edit has to work inside stanzas (§8.1).

---

## 6. The matrix plan (deprecated)

`router = "matrix"` keeps working: `build::plan_matrix` runs the co-residency
knapsack and `matrix::render_router` writes the result under `routing.router`
(`use: matrix`). Every build under it warns that it is deprecated, and switching to
it and applying is the one-key rollback from the capacity router: the capacity keys
are removed in the same write.

### 6.1 Heavies and the knapsack

A logical model is **heavy** if it can't co-reside with even the smallest other
unit (`baseline + size + min_other + aux_cost > ceiling`) - a footprint fact, not a
config flag. Heavies are declared alone (+ aux + any images that still fit).

For the other units, the plan enumerates the **maximal** fitting subsets (a
recursive knapsack), maximal meaning no further unit fits, in GB or in slots. Maximal
packs are recorded **inline** during the walk (a pack is maximal iff no unit outside
it still fits) rather than by enumerating every fitting subset and filtering, which
would be quadratic in the subset count. The common "whole light roster co-resides"
case short-circuits to a single pack without recursing. Enumerating maximal packs is
nonetheless worst-case exponential (many distinct pairwise-fitting units yield
~C(n,k) packs), so the walk runs under a work budget and a 1024-pack bound; past
either, `on_overflow` decides: `group` keeps the packs found so far and warns (a safe
under-declaration - a smaller matrix never OOMs), `error` refuses.

Pack order carries no meaning to llama-swap, which treats every declared set alike,
so the only thing it has to be is **stable**: the size comparison is quantised to
0.1 GB (an order of magnitude above the sampler's own quiet threshold) and membership
breaks the remaining ties, so a re-measure that moves a total by hundredths of a GB
does not rename sets and make `drift` report an identical matrix as changed.

### 6.2 Images beside each base

A pack is maximal in **LLM units**, which does not mean the ceiling is full: two
20 GB models on a 100 GB box leave room for an image server. The images that fit go
into the pack's own expression, because llama-swap treats any subset of a declared set
as valid - `a & b & img` licenses `a & b` too, so it costs no extra set.

Which images fit is enumerated rather than filled. Each image unit can be resident
whole, and a `[groups]` alternation can also be resident **narrowed** to its members up
to some size, so one large member does not keep the rest of the group out of a set it
does not fit in. Beside each pack, each light unit and each heavy, the builder declares
every **maximal** choice of those options that fits in the GB and slot headroom left:
no further image unit could be added and no narrowed alternation widened. A base with
room for several choices gets one set per choice (`pack3`, `pack3_2`, ...), ordered by
image count, then size, then membership, so the names are stable across a re-measure.
Past 64 choices beside one base the rest are dropped with a warning, a safe
under-declaration.

The images take the headroom the LLM knapsack left rather than competing for it, so
the matrix plan will not trade an LLM away to fit two images.

### 6.3 Emission and pruning

The block is a set of named DSL expressions (`SPEC.md` §3.3 for the grammar, §3.4 for
the shapes):

- `aux` - the ride-along pool, referenced elsewhere as `+aux` (omitted when there
  are no aux models).
- one `g_<name>` helper per unit with more than one member - the alternatives (`|`),
  so a long OR-list appears once and is referenced by `+g_<name>`. A single-member
  unit is referenced by its bare id (no helper).
- `images` - the image pool (`&`, + `+aux`).
- one `pack*` per maximal fitting combination of logical models (`&`, + `+aux`), and
  one per maximal image choice beside it (§6.2).
- one `llmimg_*` per logical model and maximal image choice that still fits.
- one `heavy_*` per heavy unit and maximal image choice.
- `evict_costs`, one per model in the matrix (§4.7). No `vars:` are emitted: sets
  use full model ids.

There is no fan-out cap: llama-swap v244+ solves the matrix symbolically, at a cost
linear in the number of sets, so no set is dropped for how many combinations it
expands to. What is dropped is a set that declares nothing new: llama-swap treats any
subset of a declared set as valid, so a set whose every combination another set also
allows is one more line of config and one more line in every diff. After emission,
each set's `&` terms (helpers expanded) are matched against every other set's (a
bipartite matching: each term to a distinct term offering at least its ids, with an
id bitmask ruling out most pairs first), and a covered set is dropped. A single-unit
pack carrying the images that fit, covering that unit's `llmimg_` set, is the usual
case. A set referenced by `+name` is never dropped.

---

## 7. Validation: does the sum hold?

The fit predicate adds solo footprints. `validate` is the only step that checks that
addition against the device: it takes the tightest combination the matrix knapsack
finds (under either router, since both plan from the same footprints; `--set` names a
matrix set), loads it for real and compares settled occupancy against the
prediction, recording `additivity_check` in `_box.json`. llama-swap has to keep the
members resident together, so it runs after `build --apply`. A **positive** error
means the models together hold more than predicted, so every planned combination sits
closer to the ceiling than the plan says; it is reported against `margin`, which is
the slack meant to absorb it. It belongs to `measure`'s side-effect profile
(GPU-touching, lockfile-guarded), not `build`'s (SPEC §7.5).

---

## 8. Writing the config

### 8.1 The structural edit (`yaml_edit`)

The config is hand-maintained: its comments, blank lines, quoting and key order are
the operator's, and none of them survive a parse-and-reserialize round trip. So
`yaml_edit` edits the text itself, by YAML structure (indentation, keys, block
scalars, multi-line flow nodes), and uses `serde_yaml` only to verify the result. It
writes exactly three things:

- the `router:` child of a top-level `routing:`, preceded by the router marker (the
  tool owns the router choice, so the whole subtree is replaced; other `routing:`
  children stay);
- under the capacity router, each stanza's generated keys as its last keys, under
  the model marker, one flow-style line per key, so a rebuild that changes one value
  changes one line;
- the removal of a legacy top-level `matrix:` / `groups:` block, with the legacy
  generated header that heads it, since llama-swap refuses both forms together.

Where the structure is ambiguous it refuses rather than guesses (a tab in the
indentation, a flow-style or alias stanza that needs keys, a hand-written
`capacities`/`evict_cost`, more than one document). The result is never returned
unverified: it is parsed and compared, value for value, with the original, with the
generated parts stripped from both sides (SPEC §9).

### 8.2 Apply, verify, roll back

`build --apply` (there is no standalone `apply` verb) is the only writer of the live
config (Principle #5):

1. **Edit** in memory (§8.1); a refusal writes nothing.
2. **Version gate** - read `GET /api/version`. A llama-swap older than the router
   needs (v267 capacity, v244 matrix) refuses the write; one that cannot be read is a
   warning.
3. **Back up** the current config to `config.yaml.pre-matrix.bak`.
4. **Write in place** - the same file, truncated and rewritten, so a bind mount or a
   watcher on the inode keeps seeing it; llama-swap's `-watch-config` hot-reloads it.
5. **Liveness-check** - ping `/v1/models` after the write and again 3 s later to
   confirm llama-swap is still serving. This loads no model and touches no GPU; and
   since llama-swap keeps the old config when the new one is invalid, a pass means
   "the service survived", not "the new routing loaded" - its log is the check, and
   under capacity the eviction line (§5.1). `--no-verify` skips this step.
6. **Roll back** - if the service stops answering after the write, the original text
   is written back and the apply fails.

A *functional* check costs GPU time, so it is not part of `apply`: loading a
combination to confirm it co-resides on the device is what `validate` does (§7), as a
separate verb with `measure`'s side-effect profile.

### 8.3 Drift

`drift` reduces both the live config and a fresh build to flat `path = value`
entries (`routing.router.*`, `models.<id>.capacities.<pool>`,
`models.<id>.evict_cost`, and a legacy `matrix.*`) and lists every entry that
differs. Comments take no part, so the live figures in a generated header (the
baseline, the host totals), which move with the box between builds, never make an
unchanged plan read as drifted, and a difference is named rather than reported as
"differs" (SPEC §10).

---

## 9. Crate & module layout

A Cargo workspace (matches the house style):

```
crates/llama-matrix/            # thin CLI: clap, --json/--llm/-v, delegates to core
  src/main.rs
  src/completions.rs            # completions + man, generated from the clap def
  tests/cli.rs                  # what the CLI is supposed to do
  tests/regressions.rs          # what it once did wrong: one test per confirmed bug
crates/llama-matrix-core/
  src/lib.rs
  src/config.rs                 # parse llama-swap config.yaml (roster + cmds); macro expansion
  src/policy.rs                 # llama-matrix.toml: router/budget/margin/host budget/caps/roles/groups/types/paths/evict_costs
  src/settings.rs               # `configure` get/set/unset/list/keys (SETTINGS table)
  src/model.rs                  # per-model record: id, cmd, type, file, mem_cmd, param_hash; Gufo tasks, caches
  src/param_hash.rs             # strip-list → hash; the memory-command diff
  src/platform.rs               # GpuMemory trait + AMD sysfs / NVIDIA / Apple Silicon; host RAM
  src/measure.rs                # phase 1: trigger→ready→stabilize; solo residency; Gufo pool; lockfile; validate
  src/cache.rs                  # measurements/ per-model store + retention + migrate
  src/weights.rs                # what a cmd loads off disk: shard chains, the weights floor
  src/build.rs                  # resolve_footprints (shared); the matrix plan: variant-collapse, roles, knapsack, heavies, images, pruning, host checks, evict costs
  src/capacity.rs               # the capacity plan: pools and per-model usage; renders router + stanza lines
  src/matrix.rs                 # renders the matrix plan's router subtree
  src/plan.rs                   # Planned: the plan for the configured router, behind one type
  src/yaml_edit.rs              # text-preserving structural edit of config.yaml, verified by a parse
  src/apply.rs                  # version gate → edit → backup → in-place write → liveness → rollback
  src/drift.rs                  # live routing vs a fresh build, as path = value entries
  src/report.rs                 # typed --json shapes, one per verb
  src/ui.rs                     # stdout/stderr discipline + colour
```

The CLI is a thin `--json`-emitting layer; every capability is a typed function in
core. `measure` and `build` stay separate subcommands with separate side-effect
profiles (Principle #8).

---

## 10. Configuration surface

`llama-matrix.toml` holds policy, separate from llama-swap's `config.yaml`:

- **Scalars** (including `router`) are managed through `llama-matrix configure
  get/set/unset/list/keys` - a validated, shell-completable, comment-preserving
  surface (never hand-edit guesswork). `configure keys` is the list; `SPEC.md` §1.1 is
  the contract.
- **Structured tables** (`[paths]`, `[roles]`, `[groups]`, `[types]`,
  `[evict_costs]`) are hand-edited.

`llama-matrix setup` provisions the file on first run: it discovers the llama-swap
config, sets the endpoint, probes the GPU to auto-detect the total, and writes a
starter `llama-matrix.toml` with `budget` set to the full detected pool (plus a
comment on reserving some). To reserve room for other apps, lower it afterward with
`configure set budget <GB>`. See `SPEC.md` for the full schema and `WORKFLOWS.md`
for the operating loops.
