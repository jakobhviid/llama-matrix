# WORKFLOWS.md - how you operate llama-matrix

The day-to-day loops - *what you run and when*, not the schema (`SPEC.md` is *what
you write*; `ARCHITECTURE.md` is *how it works*). Written to be driven by a human
**or** an LLM/agent: every command takes `--json`, and every interactive step has a
flag path that skips the prompt, so the whole lifecycle runs non-interactively.
Compiled into `--llm`.

## Model (read this first)

- llama-swap keeps several models resident and evicts on demand, but **trusts a
  declared `matrix:` block** - it never checks free memory. llama-matrix generates
  that block from **real measured footprints** so every declared combination
  physically fits (never OOM) while allowing as many concurrent models as fit.
- **Two phases.** `measure` loads each model alone and records its footprint
  (GPU-touching, slow, cached). `build` is pure math over those footprints and
  emits/splices the block (fast, safe anytime). `validate` belongs to the first
  phase: it loads a whole declared combination and checks that the footprints really
  sum, so it evicts your warm models the same way a sweep does.
- **What llama-matrix touches.** Your llama-swap `config.yaml` (the roster -
  llama-matrix reads it, and only ever rewrites the generated block). A
  `measurements/` directory (one small JSON per model, the per-box cache
  llama-matrix owns). `llama-matrix.toml` (your policy - budget, margin, caps, groups).
- **Golden rule.** Under-declaring a fitting combo is safe; over-declaring OOMs. So
  after any change to a model's *memory* settings (`-c`, `-np`, quant, add/remove),
  re-measure the affected model and regenerate.

---

## Loop 0 - First-time setup

```
llama-matrix setup
```

Discovers your llama-swap `config.yaml`, sets the `endpoint`, probes the GPU to
auto-detect the total pool, and writes a starter `llama-matrix.toml` with `budget`
set to the full detected pool (plus a comment on reserving some). To reserve room
for other apps, lower it: `llama-matrix configure set budget <GB>`. Forms:

```
llama-matrix setup --config /path/config.yaml --endpoint http://host:8080   # scriptable
llama-matrix setup --json     # reports what it discovered; does not prompt
```

If no GPU sensor is found, set the budget yourself before measuring:

```
llama-matrix configure set budget 50
```

---

## Loop 1 - The core lifecycle (measure → build → apply → validate)

The loop you run whenever the roster or a model's memory settings change:

```
llama-matrix measure                 # sweep: load each changed model, record footprint
llama-matrix build                   # preview the generated matrix block (prints; no writes)
llama-matrix build --out matrix.yaml # …or write it to a file instead of stdout
llama-matrix build --apply           # …or splice into config.yaml (backup + liveness check + rollback)
llama-matrix build --apply --no-verify   # …or a pure backup-and-splice (no network round-trip)
llama-matrix validate                # …then load the tightest declared combo: does the sum hold?
```

- `measure` is **incremental** - a model whose footprint-affecting flags are
  unchanged is a cache hit and is skipped. A first/full sweep loads every model
  (minutes); subsequent runs usually load nothing at all. One
  exception: an entry whose allocation was never **confirmed** is re-measured rather
  than reused. A store holding no confirmations therefore sweeps in full (budget the
  time for it); one holding them re-loads only what is suspect.
- A sweep reports each model as it starts and finishes (`[3/26] loading x …`) on
  stderr, so a long one is visibly alive and `--json` is unaffected.
- **Quiesce the box before a sweep.** A footprint is a *solo* footprint, and any
  client that asks llama-swap for a model during a sample window puts its memory in
  someone else's number. Go looking for the periodic callers specifically: health
  probes, RAG pollers, scheduled jobs. `measure` reports what it catches (a resident
  that arrives is flagged `contended`, one that leaves fails the model outright, and
  a moved empty-pool baseline flags the run), but a quiet box needs none of that.
- Read the sweep's warnings before building. Two of them mean different things:
  *recorded WITHOUT confirming the allocation finished* is actionable (the number may
  be short - re-measure, and check the model's trigger works), while *recorded without
  confirming llama-swap loaded the measured command* is informational, and on a
  llama-swap that does not report the command it launched it can be permanent for a
  backend with no `/props`.
- **Host RAM is a second budget.** `build` totals each declared set against the host
  as well as the GPU, and a set that is over is named with the arithmetic (it is still
  emitted; set `on_host_overflow = "exclude"` to leave it out). The dominant term is
  llama.cpp's host-side prompt cache, 8192 MiB per llama-server whether or not `-cram`
  appears in the command, so bounding it with `-cram <MiB>` is usually what turns a
  warning off - and the warning names the largest value that would, so there is
  nothing to compute. A store with no `d_host` gets no host check and says so;
  re-measure to enable it.
- **`build` tells you what a model costs configured differently**, when this box has
  already measured it: the store keeps one footprint per distinct set of memory flags,
  so a model re-measured after a `-c` change keeps both. Reported largest-saving-first
  with the tokens that differ. Not a recommendation, since a smaller footprint is
  usually a smaller context, but the price is measured rather than guessed, which is
  what you want when a pack will not fit.
- `build` selects each model's *current-config* footprint, collapses variants,
  runs the knapsack, and emits the block. Always preview before `--apply`. If the
  header carries an *unconfirmed footprint* warning, the sets it names are the ones
  that may not fit; re-measure, or set `on_unconfirmed = "exclude"` to leave those
  models out until you have.
- `--apply` backs up `config.yaml`, splices on the generated marker, waits for the
  hot-reload, verifies, and rolls back on any anomaly.
- **`validate` closes the loop.** Every footprint is measured alone and then summed;
  this loads the tightest declared combination for real and compares the occupancy
  against the prediction. Run it after `--apply`, because llama-swap will not hold
  models co-resident unless the live config declares them (if it will not, `validate`
  reports which ones never became ready and records nothing). A **positive** error is
  the one that matters: the models together hold more than their solo footprints
  predicted, so every declared combination is closer to the ceiling than the plan
  says. It is reported against `margin`, which is what has to absorb it. `--set
  <name>` tests a named set instead of the tightest, for when you have a specific
  worry rather than a general one. Budget the time on an image-heavy set: an image
  model's load-trigger is a full generation at `probe_image_size`, so validating one
  costs an image per diffusion server.

Add `--json` to any step to capture structured output for an agent to inspect and
feed to the next.

---

## Loop 2 - Add / change / remove a model

1. Edit your llama-swap `config.yaml` (add the stanza / change `-c`/`-np`/quant /
   remove it). It hot-reloads on its own.
2. `llama-matrix measure` - measures the new/changed footprint (unchanged models
   are cache hits; a changed one gets a **new** measurement added alongside the old,
   so reverting later is instant). Scope it with `--only <id>[,<id>]` to touch just
   one model, or force a re-measure with `--force`.
3. `llama-matrix build --apply` - regenerate and splice.

A non-memory edit (port, reasoning toggle, comments, TTL) doesn't change the
param-hash → no re-measure and the matrix is identical, so no regeneration needed.

`measure` does not take the hot-reload on trust: before recording, it confirms that
the server llama-swap actually loaded is running the command it just hashed. If you
measure a config llama-swap hasn't picked up yet (or a copy of one), the model is
reported as failed with both context sizes rather than filed under a footprint it
never had. So there is no need to pass `--force` after a memory-flag change: a
changed flag is a new hash, and a new hash is measured.

Removing a model: drop it from `config.yaml`; its `measurements/<id>.json` is
**kept** (cheap, and re-adding is then an instant hit). Nothing is auto-deleted -
run `llama-matrix prune --yes` to clear entries whose weights are gone (a bare
`prune` only previews).

---

## Loop 3 - Plan against a different budget (no re-measure)

`build` is pure, so re-target the ceiling without touching the GPU:

```
llama-matrix build --budget 96       # optimize against 96 GB (reserve the rest)
llama-matrix build --margin 6        # more fragmentation headroom
llama-matrix configure set budget 50 # make the reservation permanent
```

Lower budget → fewer packs, more units become heavy → a tighter matrix. This is how
you carve out room for other apps on the box.

---

## Loop 4 - Curate what may co-reside

By default anything that fits may co-reside. Two knobs narrow that, and they narrow
different things.

**`[groups]` makes models mutually exclusive.** A declared group becomes one
`(a | b | c)` alternation sized by its largest member, so a set reserves room for
whichever one loads. It applies to **any** model type, images included, and it applies
whenever declared - there is no switch to turn it on:

```toml
[groups]
gemma  = ["gemma-27b-q4", "gemma-27b-q4-nothink"]
images = ["flux", "chroma", "z-image"]    # one diffusion server at a time
```

That last line is usually the big one. Five diffusion servers co-resident is the sum
of five footprints; grouped, it is the largest of them, and it costs one slot instead
of five.

**The caps limit how many may be resident**, which no GB budget can say (`SPEC.md`
§1.4). Setting one changes what `-cram` the box affords, so re-check that afterwards
(Loop 6):

```
llama-matrix configure set max_models_per_set 5         # any set, at most 5 models
llama-matrix configure set max_cache_holders_per_set 3  # at most 3 llama.cpp servers
```

Proxy entries do not count against either (they front a service llama-swap does not
allocate for, so they are reserved overhead like `margin`), and an alternation counts
once. Prefer `max_cache_holders_per_set` when the concern is host RAM: it counts the
servers that hold a prompt cache. Prefer `host_budget` over both when the store has
`d_host`, because that is a measurement and these are proxies for one.

**Expect the block to get bigger, not smaller.** Packs are maximal by GB, so capping
cardinality makes every combination of exactly the capped size maximal. Measured on a
14-unit roster: uncapped 208 packs, capped to 5 models **294**, to 4 models 267, to 3
models 81. It declares strictly less co-residency and often strictly more sets, so
watch `on_overflow` if you cap low on a wide roster.

**If a build would exceed llama-swap's 1000-combination cap**, llama-matrix never
emits an invalid block. By default (`on_overflow = "group"`) it **omits** the
over-cap set and warns (a `# WARNING:` in the block and a `--json` warning) -
omitting a combination is safe (it just declares less, never OOMs). To cover those
combinations, split the offending group in `[groups]`. Set `on_overflow = "error"`
to make it refuse the whole build instead.

---

## Loop 5 - Inspect without changing anything

```
llama-matrix drift        # current config's matrix vs what build would generate now
llama-matrix build        # print the would-be block (no writes)
llama-matrix configure list   # effective budget / margin / caps / endpoint
```

All read-only and safe to run anytime.

---

## Loop 6 - The host budget says most of your sets are over

Expect this on the first build after a store gains host measurements, and expect it to
be dramatic: the dimension switches on against a roster whose commands do not state
`-cram`, so **every llama-server is assumed at llama.cpp's 8192 MiB default**. On the
reference box that put 208 of 229 declared sets over the ceiling. Nothing is broken and
nothing changed on the box; a budget that was never checked is now being checked.

Work it in this order. Each step is derivable from data the tool already holds.

**1. Read the shape, not the names.** `build --json` gives `host_over_shape`: the range
the over sets span, whether they all hold the same number of cache holders, and any
model present in all of them. One recurring composition is a different problem from a
diffuse one, and the set names are interchangeable.

**2. Size `-cram` from the server's own history.** `GET /api/metrics/activity` gives
`tokens.input_tokens` per request with `tokens.cache_tokens` beside it. Segment by
model: a periodic health probe with 2-token prompts will dominate the percentiles.
Client-side chat logs are not a substitute - they show what a client *could* send, not
what reached the server, and the two can differ by two orders of magnitude.

**3. Set it per role, not uniformly.** `-cram` is per entry. Servers that cannot fill a
cache (embed, rerank) go to a floor; the chat models take the remainder. On the
reference box two aux servers at `-cram 512` freed 15 GiB of assumption, which is what
let the LLMs run at 2560 instead of the 1792 a uniform prescription named. Rebuild
after each change: the prescription re-solves against what you have declared.

**4. Still over? Choose deliberately, and sweep.** Either `on_host_overflow =
"exclude"` (drop the offending sets, keep the cache) or a smaller uniform cache (keep
every set, cache less). The curve has a cliff, so sweep it rather than guessing:

```
-cram 2560 -> 294 packs,   0 excluded      3584 -> 154 packs, 140 excluded
-cram 3072 -> 284 packs,  10 excluded      4096 ->  64 packs, 230 excluded
```

**5. Only then reach for a cardinality cap.** `max_cache_holders_per_set` bounds
processes rather than gigabytes, and it does not move the clean threshold - it reduces
how many sets exceed it. Compare the grid (cap x `-cram`), not the boundary: two caps
can look identical at the threshold and differ by twenty excluded packs above it.

---

## Loop 7 - Verify & roll back

`build --apply` does a **liveness check** automatically - it pings `/v1/models` to
confirm llama-swap is still serving, and rolls back if not. It does **not** load
models or touch the GPU.

For a *functional* check (or after a `--no-verify` splice):

1. Confirm a clean reload (llama-swap accepted the config; no `error`/`invalid`).
2. **Co-residency:** `llama-matrix validate`. It loads the tightest declared
   combination and reports what it actually occupies against the prediction.
   `--set <name>` checks a particular one instead.
3. **Eviction** is the part still worth doing by hand: request a heavy model and
   confirm the pack is evicted, aux is kept, and occupancy stays under budget.
   Nothing automates this, because it is a claim about llama-swap's solver rather
   than about memory.
4. **Rollback** if anything is off - restore the backup `config.yaml` (it
   hot-reloads), or revert the file in version control.

---

## Loop 8 - The wrong model keeps getting evicted

Symptom: two models you use together alternate on every request, each swap paying a
full reload, while models you have not touched in hours stay resident. Read the
`matrix:` decision line in the llama-swap log:

```
matrix: model=<requested> set=<chosen> evict=[<what it dropped>] cost=<n>
```

`cost` is the summed eviction cost of what the chosen set drops, and llama-swap picks
the cheapest. If it dropped the model you were using, that model was priced too low
relative to what it kept.

**The defaults rank by model type**, ordered by what it costs to get each one serving
again. Every one is overridable, and a per-id pin beats everything:

```toml
[evict_costs]
llm         = 26   # derived by default as (sum of image costs + 1), floor 20
image       = 5    # a diffusion server: `ready` is fast but the first generation is not
rerank      = 4
embed       = 3
stt         = 2
"tts-proxy" = 1    # a placeholder fronting a service that is already running
aux         = 3    # shorthand: sets embed/rerank/stt/tts/tts-proxy at once

[evict_costs.models]
"qwen3-coder-30b" = 40       # this one outranks even the other chat models
"scratch-model"   = 1        # …and this one is always the first to go
```

Resolution order is: a `[evict_costs.models]` pin, then the tier for the model's
**type**, then `aux` where it applies, then the built-in. Higher = costlier to evict =
prefer to keep. Positive integers only; a `0` or a value over 1000000 is rejected when
the policy is read, and a pin naming no model in the matrix is a warning (usually a
typo).

Two traps worth knowing:

- **Pinning `llm` bypasses the derivation**, and the derived value exists so that
  keeping one conversational model beats keeping the *whole* idle image pool. Below
  the pool's sum the solver will drop a chat model to keep image servers nothing has
  touched, so the build warns if your pin no longer clears it.
- **A tier is per type, not per pool.** Moving a model in or out of `[roles] aux`
  changes when it rides along, not what it costs to evict.

Then `llama-matrix build --apply` and re-request the model: the decision line should
name a set that keeps it. Costs are a tie-break among combinations that **already
fit**, so retuning them can never make a set unsafe.

Two things this cannot fix, so check them first:

- **Capacity, not policy.** If two models plus aux exceed the ceiling, no cost
  assignment holds both - they share no declared set. `llama-matrix build` shows which
  sets exist; if the pair appears in none, you need a smaller quant or a bigger budget.
- **Recency.** Costs rank *types*, not "the model I used 30 seconds ago". A model
  untouched for hours is priced exactly as it was when it was hot, so two
  equally-priced models that do not fit together will still alternate. Price one above
  the other to break it (`ROADMAP.md`'s *evict_cost from recency* is the real fix, and
  records why pricing by
  reload time alone would be worse).

---

## Agent recipe (fully non-interactive)

```
llama-matrix setup --config "$CFG" --endpoint "$EP" --json
llama-matrix measure --json                 # inspect: any FAILED models?
llama-matrix build --json                    # inspect: overflow warnings? every set fits?
llama-matrix build --apply --json            # splice + verify; check the verify result
llama-matrix validate --json                 # inspect: `error` positive and > margin?
```

Each step's `--json` is designed to be inspected and gated on before the next: a
`FAILED` model means excluded-from-matrix (surface it); an overflow warning means a
strategy decision is pending; a failed verify means the change was rolled back.

### What to gate on

`measure --json` reports each outcome as its own key, so a driver can act on the one
it cares about instead of parsing prose. Split by what they mean:

| key | it means | act on it? |
|---|---|---|
| `measured`, `cached`, `adopted` | ids that now have a footprint (loaded, reused, or recovered from a renamed id) | no |
| `failed` | `{id, reason}`; excluded from the matrix | **yes**, surface it |
| `skipped_missing` | a weight file, or a shard of one, is not on this host | **yes**, the config or the mount is wrong |
| `unconfirmed_allocation` | `{id, reason}`; the footprint may be **short**, which is the direction that OOMs | **yes**, re-measure |
| `no_empty_pool` | the pool was never seen empty, so every footprint here is a delta over something else | **yes**, quiesce and re-measure |
| `baseline_was` | the empty-pool baseline moved; an increase is what a pool that only *looked* empty produces | **yes** if it went up |
| `contended` | `{id, reason}`; something else was resident, so the footprint is **too high** | no, but re-measure to recover the packs |
| `changed` | `{id, previous, current, previous_measured_at}`; same box, same flags, a different number | no, but at most one of them is right |
| `unverified_serving` | llama-swap could not confirm which command it ran | no, informational |
| `below_weight_floor` | the footprint is under 0.90 of the weights on disk; partial offload is a legitimate cause | no, a signal |
| `weights_unknown` | `{id, reason}`; the weights could not be totalled, so this footprint carries no floor at all | **yes**, a `[paths]` gap or a short shard set |
| `weights_refreshed` | stored weight totals corrected against the files on disk; costs no GPU time | no |
| `baseline`, `detected_total`, `host_baseline`, `host_total` | the box, as measured | no |

`build` also reads back what `validate` last recorded: an additivity error the
`margin` cannot absorb becomes a warning there too, so the evidence reaches the step
that depends on it rather than only the step that produced it.

`build --json` reports the plan: `budget`, `ceiling`, `packs`, `heavies`, `sets`,
`excluded`, `unconfirmed`, `warnings`, plus the host dimension and the alternatives it
found.

| key | it means | act on it? |
|---|---|---|
| `host_ceiling` | what each set was checked against; **`null` means not checked**, which is not the same as checked-and-fine | **yes** if null and you care about host RAM |
| `host_over` | per set over that ceiling, decomposed: `baseline` / `measured` (Σ `d_host`) / `caches` (Σ `-cram`) / `holders`, plus its heaviest members. Nothing to re-join to the store by hand | **yes**, see `host_cram_gb` |
| `host_over_shape` | what they have in **common**: the range, a shared `common_holders` count when every one has the same, and `always_present` models (aux excluded, since it rides in everything). With hundreds over, this is the actionable part | **yes**, read this before the list |
| `host_cram_gb` | the largest uniform `-cram` that brings them all under, reported under `warn` and `exclude` alike; `null` *with* a non-empty `host_over` means no `-cram` can, because the overrun is in measured memory | it is the fix |
| `cheaper` | per model, the cheapest other footprint this box has measured, with the tokens that differ | no, but it is where headroom is |
| `excluded` | models left out of the matrix entirely | **yes**, surface it |

`validate --json` reports one co-residency reading: `set`, `combo`, `predicted`,
`measured`, `error`, `ceiling`, `margin`, and the two ways it can be void, `absent`
and `intruders`. **A non-empty `absent` or `intruders` means nothing was recorded** and
`error` is not a measurement of anything; otherwise gate on `error > margin`.

The split that matters when deciding whether to stop: `unconfirmed_allocation`,
`no_empty_pool` and a rising `baseline_was` can leave a matrix that does not fit.
`contended` and `changed` can only leave one that is smaller than it needs to be.

---

## Cadence

- **Before a sweep, confirm the binary is current.** A store written by a newer
  llama-matrix is read partially by an older one - unknown fields are dropped
  silently, and `--llm` prints that build's own guide with nothing in it suggesting a
  newer release exists. The tool now says so when it can (it reads the store's
  `written_by` stamp), but that only fires once you have already run against a newer
  store; `llama-matrix --version` against the releases page costs a second.
- **Routine:** run Loop 1 after any memory-affecting roster change. The incremental
  cache keeps it cheap.
- **Rare:** a full `measure --force` sweep - only when you suspect a stored number
  is stale (a suspicious footprint is only as fresh as its last real load).
- **Anytime:** `build`, `drift`, `configure list` - pure and read-only.
