# ROADMAP.md - what llama-matrix does not do yet

Deliberately deferred work, and the reasons. **Nothing here describes shipped
behaviour** - that lives in `README.md`, `WORKFLOWS.md`, `SPEC.md`, `ARCHITECTURE.md`
and `PRINCIPLES.md`. An item that gets built leaves this file.

The plan is intentionally conservative: it never OOMs, at the cost of leaving some
headroom on the table. Most items below trade that conservatism for tighter packing.
Compiled into `--llm`.

## Deferred

Roughly in order of value-to-effort:

### Validate a combination the capacity pools admit

`validate` takes the tightest combination the matrix knapsack finds, under either
router, and `--set` accepts only a matrix set name. Under the capacity router there
are no set names, and the binding claim is a different one: the fullest combination
llama-swap would admit under **every** pool (`gpu`, `ram`, `models`, `caches`, the
group pools), from the usages written, MiB rounding included. Choose that
combination from the capacity plan, and let `--set` take an explicit list of model
ids, so an operator can put a specific worry on the device without switching
routers.

### `measure --store <dir>`

The store is always `measurements/` beside `llama-matrix.toml`. Measuring into a
scratch store would let a trial sweep (new flags, a candidate model, a different
`probe_image_size`) be taken and compared without mixing its entries into the store
every build reads, and `build` would need the same flag to plan from it. The store is
keyed by param-hash, so what is open is how a scratch store is merged back, not how
it is read.

### Confirm the reload landed

`apply`'s liveness check proves llama-swap still answers, not that it accepted the new
config: a rejected config leaves the old one live and still serving. llama-swap's log
says which, and under the capacity router the first eviction prints the `capacity:`
line. `measure` already reads `/logs/stream/upstream` for Gufo; reading the proxy's
own log after the write would turn "check the log" into a reported result.

### `build --explain <id>` and a `fits` query

The plan carries how each usage was derived, and the preview shows only the result.
`build --explain <id>` would print one line per pool ("ram 2980 = d_host 420 + cache
2560 from `--cache-ram-bytes`"), and `llama-matrix fits <id> <id> ...` would answer the
question an operator asks ("will this unload the house model?") with yes or no and the
headroom per pool. Both are arithmetic over a pure build.

### Ask llama-swap for a strict capacity mode

llama-swap reads an omitted `capacities` as zero, so a stanza nobody charged loads
beside anything and `-validate` accepts it. `drift` names such models, but only when it
runs. An upstream option requiring every model to declare every pool would make the
gap a load error.

### Check the host budget per model, not all-or-nothing

One model without a `d_host` disables the host dimension for the whole plan, on the
reasoning that a partial sum is not a smaller answer but a wrong one. That reasoning is
right about one combination and wrong about a plan. Under the capacity router the
model with no `d_host` could be charged the whole `ram` pool (alone on the host axis,
the same treatment an unmeasured model gets on every axis) while the pool still binds
everyone else; under the matrix router a set whose members all have `d_host` can be
totalled exactly, whatever another set is missing. Check what can be checked and say
what was skipped and why.

Not hypothetical. On the reference box two models were re-measured under new
param-hashes, and the host check - the whole feature - silently stopped applying to the
other twenty-three. The all-or-nothing rule turns a two-model gap into a total outage of
the thing most likely to catch an OOM.

### Size `-cram` per model from observed prompts

The matrix plan's prescription solves one equation with one unknown, so it names a
uniform floor; the capacity plan names no value at all. The real answer is
heterogeneous by a wide margin: on the reference box an embedder and a reranker with
largest observed prompts of 2,263 and 9,275 tokens were each reserving the 8 GiB
default, and pinning those two to 512 MiB freed 15 GiB, which is what let the LLMs run
at 2560 rather than 1792.

The data exists and its shape is known. `GET /api/metrics/activity` returns
`tokens.input_tokens` per request with `tokens.cache_tokens` beside it, so a per-model
prompt distribution is one paginated read away. Two things the reference data showed,
which any implementation has to handle or it will produce nonsense: a periodic health
probe with 2-token prompts dominates the percentiles unless you segment by model, and
the long prompts that would have overflowed the cache arrived with `cache_tokens = 0`,
meaning they were not being served from it and sizing to hold them buys nothing.

What is missing beyond the read is the conversion from tokens to gigabytes, which needs
KV bytes per token and therefore something model-specific the tool does not have.
Until then it is an *advisory* feature: report the observed distribution per model
beside the cache each is holding, and let the operator do the last step.

### Record `allocate_s`

`load_s` is time to `ready`, and for a lazily-allocating backend that is not the time to
get it serving: a diffusion server is ready in about two seconds and finishes allocating
minutes later. `await_allocation` knows the trigger's duration and throws it away.

Recording it would put two existing decisions on data instead of an anecdote. The
`image` eviction tier sits above the service tiers on the argument that `ready`
understates it, and generation-peak budgeting is justified by a gap the store measures
only indirectly. Both would then cite a number the tool collected.

### Custom binary→type rules

A rule mapping a binary or flag pattern to a model type, so a roster with twenty entries
of one unrecognised backend does not need twenty `[types]` lines. Worth doing once
someone has such a roster; twenty explicit lines are not obviously worse than one rule
nobody can read.

### Auto-group detection

Derive candidate `[groups]` by normalizing ids (strip quant/mode) plus a confirmation
heuristic, so a reduction strategy needs zero hand-declaration for common rosters.

### Context-parametric footprints

Measure a model at several `-c` values to get a KV slope, then re-plan for a different
serving context without re-measuring, and answer "does X still fit beside Y if I bump X
to 128k?"

### Advise which change unlocks a *specific* combination

Reporting every cheaper measured configuration is one thing; naming the one that matters
is another. *"Switching this model to its measured 26.96 GB configuration would let it
stay resident beside Y"* means re-running the fit per candidate swap and reporting only
swaps that change what can be resident together. More expensive, and only useful to an
operator already at the ceiling.

### evict_cost from recency

The type tiers are the axis static config can express, and they cannot express
**recency**: a model untouched for hours is priced exactly as it was when it was hot,
and two same-tier models that do not fit together still alternate. Derive keep weights
from real request recency, layered over the static tiers rather than replacing them, so
the operator's declared priorities still win.

**Recency is the load-bearing half, and reload latency alone is a trap.** The store
holds `load_s`, so pricing each model by what it costs to reload looks like the
obvious move. It is not: llama-swap evicts whatever is cheapest to evict, so a large
slow model becomes permanently unevictable. Concretely, with `glm-4.5-air` (74 GB,
100 s) and `gemma-4-26b` (24 GB, 22 s) resident and a third model requested,
llama-swap always drops gemma, and it will keep doing so however long glm has sat
idle. The type tiers do not have this problem, so latency-derived costs would be a
regression.

The right shape is the product:

```
keep(M) ≈ decay(time since M was last requested) × reload_seconds(M)
```

probability of being wrong × cost of being wrong, floored at 1. Latency alone
assumes the probability is uniform; recency alone assumes the latency is, and on
the reference box that is wrong by 50x (1 s to 100 s). The product also retires
the `Σ image costs + 1` derivation, because an idle image server decays to 1 on its
own.

Two things to settle before any of it:

- **Config churn.** Costs that track traffic have to be rewritten on a timer, and
  each rewrite hot-reloads llama-swap. Whether a reload preserves residency decides
  whether this is viable at all: if it evicts, the cure thrashes worse than the
  disease. Unverified; test on a quiet box first.
- **What `drift` should call in sync.** `drift` lists each differing entry, so a cost
  refresh shows up as `evict_cost` lines only, but it still reads as out of sync.
  Derived costs need `drift` to tell *the pools or sets differ* (structural,
  actionable) from *only the costs differ* (expected), so a refresh is quiet and a
  real config change still shows.

Plus the obvious guard: an explicit `[evict_costs.models]` pin must still win, or a
busy hour overrides a deliberate decision.

The data source exists. `GET /api/metrics/activity` (llama-swap v251+) returns
per-request records carrying what this needs:

```json
{"data": [{"id": 4235, "timestamp": "2026-08-30T19:48:32Z",
           "model": "qwen3-embedding-4b-q8", "req_path": "/v1/embeddings",
           "resp_status_code": 200, "duration_ms": 31, "tokens": {…}}]}
```

So the open questions are design, not discovery: how far back to look, how to decay
recency into a weight, and how to combine it with a declared tier without letting a
busy hour override a deliberate `[evict_costs.models]` pin. The one that has to be
settled first: derived costs change whenever traffic does, which turns `build` from
pure-over-the-store into pure-over-the-store-and-a-time-window.

### Dynamic margin

Scale the safety margin with how many models are resident (more co-resident models →
more compute-buffer slack; under the capacity router that is a per-model surcharge on
`gpu` usage, since a pool is linear), or derive it from this box's measured
additivity error, instead of a flat value.

`validate` supplies the measurement it would scale from (SPEC §7.5), and the first
readings on the reference box are tight and *negative*. That is **not** a licence to
shrink the default margin and the item must not be read as one: two samples, one
box, one backend mix, one load order, and the margin also absorbs the transient
generation peak, footprint drift between measure and use, and whatever a different
load order fragments. What it justifies is the feature's shape - derive from the
box's own error rather than a constant, and require several validations first.

### Generation-peak budgeting

Plan against `max(d_total, peak_total)` under a policy knob, so a diffusion step's
transient allocation is budgeted when co-running near the ceiling. `peak_total` is in
the store (SPEC §2), so the work is in the plan and a policy knob, not in measurement.

Deferred on the numbers: the peak sits 3-7% above the resident footprint (SPEC §2),
several times inside the default 4.0 GB `margin`. It becomes worth doing if `margin` is
tuned close to zero, or if a backend turns up whose peak is a larger fraction of its
footprint.

### More platform backends

`rocm-smi` and other AMD paths where sysfs isn't available.

### Multi-GPU / multi-node

The NVIDIA backend sums every visible GPU into one pool, which over-states what any one
model can use. Per-device budgets fit the capacity router naturally (one pool per
device, each model using the device its command places it on), but they need a
per-device reading in `measure` and a per-device footprint in the store. Under the
matrix router the same change makes the knapsack multi-dimensional (the Multi-Choice
Multi-Dimensional Knapsack).

### Per-pool VRAM/GTT split beyond AMD

A per-pool read for the backends that report no split, and a consumer for it -
`build` uses only `d_total`, so the split is recorded for insight and to feed
*multi-GPU / multi-node*'s per-device budgets.

### Finish moving CLI orchestration into core

(house guidelines D6). The remaining provisioning glue in `main.rs` - the legacy-store
migration decision in `open_store`, and `prune` / `setup` discovery - could follow
`Planned::resolve` into the library, so a second frontend never has to reimplement it.

### Matrix router only

These improve the deprecated matrix router and are worth doing only while it is
supported. The capacity router has no sets to enumerate, so none of them applies to it.

- **Per-variant packs.** A unit that alternates (`(a | b)`) is reserved at its largest
  member's footprint in every pack it joins. Enumerating packs **per variant** would
  recover the headroom where members differ in size, at the cost of multiplying the
  set count by the alternation width, against the 1024-pack bound.
- **Knapsack LLM units and images *together*.** Images take the headroom the LLM
  knapsack left rather than competing for it, so the matrix plan never trades an LLM
  away to fit two image servers. The general form needs maximal groups over the union
  of both, and a careful look at the combination count that produces.
- **Report the trade curve, not one point of it.** `-cram` and the cardinality caps
  are chosen by walking a curve with a cliff in it (SPEC §1.4.1), and the plan reports
  a single point on each. A pure `build` could re-solve at two or three points and
  print the shape; the risk is turning one number into a table nobody reads.
- **GTT spill in the per-set host check.** The capacity `ram` pool holds back what a
  full `gpu` pool takes from host RAM beyond dedicated VRAM (SPEC §3.2). The matrix
  router's per-set host total does not yet add each set's own overflow past
  `vram_total`.
- **Readable output (short vars / set names).** Mint `vars` aliases (and/or shorter set
  names) so the block reads `+g_gemma` rather than `+g_gemma_4_26b_a4b_q4qat`. Cosmetic;
  full ids work as-is on llama-swap v243+. The `vars:` syntax is not in the README
  shipped in the llama-swap image (checked against v251), and guessing at it would risk
  writing a block a live server rejects. Shorter *set names* need no upstream knowledge.

## Premise risk (track this)

**Additivity is the premise, and it is unvalidated until `validate` says otherwise.**
Every footprint is measured alone and the plan adds them: the capacity router sums
usages against a pool by construction, and a matrix set is a sum. If models together
hold more than their solo footprints (allocator fragmentation, a shared buffer, a
per-process driver reservation), every combination sits closer to the ceiling than
the plan says. Two readings on the reference box came out slightly negative (SPEC
§7.5), which is evidence for one box, one backend mix and one load order, not a
general result. `margin` is what absorbs the gap, and only `validate` measures it.

**llama-swap's eviction search is bounded.** The capacity router searches at most
100k nodes from a greedy seed, so on a wide roster the eviction plan it picks is a
good one rather than provably the one with the lowest summed `evict_cost`; its log
line says `search_limited` when that happened. llama-matrix does not read that line,
and how llama-swap behaves when the bound is reached on a wide roster is untested
here.

**llama-swap moves fast.** Routing moved under `routing.router`, the capacity router
arrived in v267, and the matrix solver changed across several releases in a short
span. The tool's premise is that llama-swap does not **measure**: its routers take
the numbers they are given. If upstream gains its own footprint measurement or VRAM
auto-detection, llama-matrix's **build** half could become redundant - but the
**measure** half (real per-model footprints on this box, and the additivity check)
keeps standalone value regardless. Mitigation: `apply` refuses a llama-swap too old
for the router; pin and test against a known version range, and watch releases for
memory awareness landing.

## Non-goals

- Managing the llama-swap install, quadlets, image builds, or model downloads.
- Managing idle-TTL policy (residency is demand-driven through llama-swap's router).
- Emitting llama-swap's legacy top-level `matrix:` / `groups:` forms (both routers are
  written under `routing.router`).
- Inventing footprints for unmeasurable models (Principle #2).
