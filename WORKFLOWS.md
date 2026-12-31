# WORKFLOWS.md - how you operate llama-matrix

The day-to-day loops: *what you run and when*, not the schema (`SPEC.md` is *what you
write*; `ARCHITECTURE.md` is *how it works*). Written to be driven by a human **or** an
LLM/agent: every command takes `--json`, and every interactive step has a flag path that
skips the prompt, so the whole lifecycle runs non-interactively. Compiled into `--llm`.

## Model (read this first)

- **llama-swap routes; llama-matrix supplies the numbers.** llama-swap decides what to
  load and what to evict. It cannot measure what a model costs on this box, so
  llama-matrix measures every model and writes the routing llama-swap reads, under
  `routing.router` in `config.yaml`. With the capacity router (the default) that is pool
  sizes plus each model's `capacities` and `evict_cost`; with the deprecated matrix
  router it is the declared sets of models that fit together.
- **Two phases.** `measure` loads each model alone and records its footprint
  (GPU-touching, slow, cached). `build` is pure arithmetic over those footprints and
  prints or writes the routing (fast, safe anytime). `validate` belongs with `measure`:
  it loads a whole combination and checks that the footprints sum as predicted, so it evicts
  your warm models the same way a sweep does.
- **What llama-matrix touches.** Your llama-swap `config.yaml`: it reads the roster, and
  `build --apply` writes only `routing.router` and two keys at the end of each model
  stanza, by YAML structure, leaving every other byte alone. A `measurements/`
  directory (one small JSON per model, the per-box cache llama-matrix owns).
  `llama-matrix.toml` (your policy: router, budget, margin, caps, groups, eviction
  costs).
- **Golden rule.** A plan that charges too much is safe; one that charges too little
  runs a load out of memory. So after any change to a model's *memory* settings (`-c`,
  `-np`, quant, a new model), re-measure the affected model and rebuild.

---

## Loop 0 - First run

```
llama-matrix setup
llama-matrix measure
llama-matrix build              # read the preview and the notes on stderr
llama-matrix build --apply
llama-matrix validate
```

`setup` discovers your llama-swap `config.yaml`, sets the `endpoint`, probes the GPU to
auto-detect the total pool, and writes a starter `llama-matrix.toml` with `budget` set to
the full detected pool. To reserve room for other apps, lower it:
`llama-matrix configure set budget <GB>`. Scriptable forms:

```
llama-matrix setup --config /path/config.yaml --endpoint http://host:8080
llama-matrix setup --json     # reports what it discovered; does not prompt
```

If no GPU sensor is found, set the budget yourself before measuring:
`llama-matrix configure set budget 50`.

Check the running llama-swap first: the capacity router needs **v267 or later**, the
matrix router v244 or later. `build --apply` asks `/api/version` and refuses an older
one.

---

## Loop 1 - The core lifecycle (measure, build, apply, validate)

```
llama-matrix measure                    # sweep: load each changed model, record its footprint
llama-matrix build                      # preview the routing (prints; no writes)
llama-matrix build --out plan.yaml      # …or write the preview to a file
llama-matrix build --apply              # …or write it into config.yaml
llama-matrix build --apply --no-verify  # …the same, without the liveness check
llama-matrix validate                   # load the tightest combination: does the sum hold?
```

**`measure`**

- It is **incremental**: a model whose footprint-affecting flags are unchanged is a
  cache hit and is skipped. A first sweep loads every model (minutes); later runs
  usually load nothing. An entry whose allocation was never **confirmed** is re-measured
  rather than reused, so a store holding no confirmations sweeps in full.
- Progress goes to stderr (`[3/26] loading x …`), so a long sweep is visibly alive and
  `--json` is unaffected.
- **Quiesce the box before a sweep.** A footprint is a *solo* footprint, and any client
  that asks llama-swap for a model during a sample window puts its memory in someone
  else's number. Look for the periodic callers specifically: health probes, RAG pollers,
  scheduled jobs. `measure` reports what it catches (a resident that arrives is flagged
  `contended`, one that leaves fails the model, and a moved empty-pool baseline flags the
  run), but a quiet box needs none of that.
- Read the sweep's warnings before building. *Recorded WITHOUT confirming the
  allocation finished* is actionable (the number may be short: re-measure, and check the
  model's trigger works). *Recorded without confirming llama-swap loaded the measured
  command* is informational, and on a llama-swap that does not report the command it
  launched it can be permanent for a backend with no `/props`.
- `measure` confirms, before recording, that the server llama-swap loaded is running
  the command it just hashed. Measure a config llama-swap has not picked up yet and the
  model is reported as failed with both context sizes, rather than filed under a
  footprint it never had.

**`build`**

- It selects each model's footprint for its *current* flags and plans the router named
  by `router` in `llama-matrix.toml`. stdout carries the preview YAML; the notes go to
  stderr: warnings, the measured cheaper configurations, hand-set footprints, whether
  host RAM is budgeted, and whether co-residency was ever validated on this box.
- Under the capacity router the preview is the `routing.router` block plus a `models:`
  list of only the generated keys, each model tagged with its basis: `measured`,
  `hand-set`, `aux` (reserved up front, uses nothing), or `alone` (charged every pool in
  full). Under the matrix router it is the `routing.router` block with the sets.
- **It tells you what a model costs configured differently**, when this box has already
  measured it: the store keeps one footprint per distinct set of memory flags, so a model
  re-measured after a `-c` change keeps both. Reported largest saving first, with the
  tokens that differ. Not a recommendation (a smaller footprint is usually a smaller
  context), but the price is measured rather than guessed.
- If a warning names an *unconfirmed footprint*, that model's number may be short.
  Re-measure, or set `on_unconfirmed = "exclude"`, which under capacity charges it every
  pool in full so it runs alone.

**`build --apply`**, in order:

1. Edits the config text by YAML structure, re-parses the result and compares it, value
   for value, with the original outside the generated keys. Any doubt refuses the write
   (see Troubleshooting).
2. Reads the running version from `GET /api/version`. Older than the router needs:
   refuse. Unreadable: warn and continue.
3. Backs up the config to `<config>.pre-matrix.bak` (for `config.yaml`,
   `config.yaml.pre-matrix.bak`), overwriting the previous backup, so it always holds the
   config as it was immediately before the last apply.
4. Writes the config **in place** (same file, same inode), so a bind mount or a file
   watcher keeps seeing it, and llama-swap's `-watch-config` hot-reloads it.
5. Unless `--no-verify`: pings `/v1/models` before and 3 s after the write, and restores
   the backup if llama-swap stopped answering.

That check proves llama-swap survived, not that it loaded the new routing: a llama-swap
that rejects a config keeps the old one and keeps answering. Its log is the check (Loop
9).

**`validate`** closes the loop. Every footprint is measured alone and then summed; this
loads the tightest combination that fits for real and compares the occupancy with the
prediction. Run it after `--apply`, because llama-swap must keep the members resident
together (if it will not, `validate` reports which ones never became ready and records
nothing). A **positive** error is the one that matters: the models together hold more
than their solo footprints predicted, so every plan is closer to the ceiling than it
says. It is reported against `margin`, which is what has to absorb it. `--set <name>`
tests a named set instead (a set name from `build --json` under `router = "matrix"`).
Budget the time on an image-heavy combination: an image model's load trigger is a full
generation at `probe_image_size`.

Add `--json` to any step to capture structured output for an agent to inspect.

---

## Loop 2 - After changing a model

1. Edit your llama-swap `config.yaml` (add a stanza, change `-c` / `-np` / quant,
   remove one). It hot-reloads on its own.
2. `llama-matrix measure` measures the new or changed footprint. Unchanged models are
   cache hits; a changed one gets a **new** measurement beside the old one, so reverting
   later is instant. `--only <id>[,<id>]` scopes it to some models; `--force` re-measures
   a cache hit. A changed memory flag is a new hash and is measured without `--force`.
3. `llama-matrix build --apply` rebuilds and writes. Under capacity, a changed footprint
   changes that model's `capacities` line and nothing else.

A non-memory edit (port, reasoning toggle, comments, TTL) does not change the
param-hash, so nothing is re-measured and the plan is identical.

Removing a model: drop it from `config.yaml`; its `measurements/<id>.json` is **kept**
(cheap, and re-adding it is then an instant hit). Nothing is deleted automatically:
`llama-matrix prune` previews entries whose weights are gone, `prune --yes` deletes them.

---

## Loop 3 - Routine drift checks

```
llama-matrix drift
llama-matrix drift --json
```

`drift` reduces both the live config and a fresh build to `path = value` entries
(`routing.router.*`, `models.<id>.capacities.<pool>`, `models.<id>.evict_cost`, and a
legacy top-level `matrix.*`), ignores comments, and lists every entry that differs:

```
warning: drift: 5 entries differ from a fresh build; run `llama-matrix build --apply`
  models: 5 changed across 5 stanza(s)
    models.mistral-5-95b-a7b-nano-q4kxl.evict_cost: 30 -> 31
    models.muse-glimmer-1.5-30b-iq4xs.evict_cost: 30 -> 31
    ...
```

A count per section (`routing.router`, `models`, `legacy matrix`) comes first. Then
`path: live -> fresh` is a changed value, `+ path: fresh` an entry the build adds,
`- path: live` one it removes; additions and changes are listed before legacy
removals. Human output shows the first 40; `--json` lists them all as `{in_sync,
router, has_routing, legacy_matrix, changes: [{path, live, fresh}], uncharged,
excluded, unconfirmed}`. `drift` exits 0 whether or not it is in sync; `drift --check`
exits 2 when it is not (1 stays an error), so a script needs no parsing.

**A model with no `capacities`.** llama-swap reads an omitted usage as zero, and its
`-validate` accepts the stanza, so a model added to `config.yaml` after the last apply
loads beside anything under the capacity router. `drift` names every such model first
(`uncharged` in `--json`) and reports drift. Measure it and apply.

Drift appears after a re-measure, a policy edit, or a hand edit of the generated lines.
It is read-only; `build --apply` brings the config back in line.

---

## Loop 4 - Moving a config from a top-level `matrix:` (llama-matrix 1.x)

A config written by llama-matrix 1.x carries the matrix as a top-level `matrix:` block,
llama-swap's legacy form. llama-swap refuses a config that has both that and
`routing.router`, so the first `build --apply` removes the top-level `matrix:` (and a
top-level `groups:`, and the old `# ==== GENERATED matrix block` header) in the same
write that adds `routing.router`.

1. **Check llama-swap's version.** v267 or later for the default capacity router. On
   v244 to v266, set `router = "matrix"` first: the same matrix, written under
   `routing.router`.
2. **Look first.** `llama-matrix drift` says the live config carries a legacy top-level
   `matrix:` and counts what the apply changes per section (for example `routing.router:
   12 added`, `models: 36 added across 18 stanza(s)`, `legacy matrix: 95 removed`), then
   lists the additions before the `matrix.*` removals. `build` shows the router it would
   write.
3. **Apply.** `llama-matrix build --apply`. It reports the removal:
   `removed the legacy top-level `matrix:` (llama-swap refuses it beside `routing.router`)`.
   `config.yaml.pre-matrix.bak` holds the 1.x config until the next apply replaces it,
   so commit or copy it before applying again.
4. **Confirm.** `llama-matrix drift` reports in sync. llama-swap's log shows the reload
   accepted and, under capacity, a `capacity: model=...` line at the next eviction
   (Loop 9). Then `llama-matrix validate`.

The policy file needs no change: the same budget, margin, `[groups]`, caps and
`[evict_costs]` drive either router.

---

## Loop 5 - Rolling back to the matrix router

The matrix router is deprecated in llama-matrix and still fully supported. Moving to it,
or back, is one key and one apply:

```
llama-matrix configure set router matrix
llama-matrix build --apply      # writes the matrix router, removes every capacity key
llama-matrix drift              # in sync
```

`llama-matrix configure unset router` (or `set router capacity`) and another apply
return to capacity. Every matrix build carries a deprecation warning. To undo a single
apply instead, restore `config.yaml.pre-matrix.bak`; it holds the config as it was before
the most recent apply, and llama-swap hot-reloads it.

---

## Loop 6 - Tuning eviction weights

Symptom: two models you use together alternate on every request, each swap paying a
full reload, while models you have not touched in hours stay resident.

**How llama-swap chooses.** Under the capacity router it keeps busy models first (it
never evicts a model that is serving; the request waits until it drains), then picks the
plan with the lowest summed `evict_cost`, then the fewest evictions. Under the matrix
router it picks the declared set whose evictions cost least. Either way, a model that is
evicted while you use it was priced too low relative to what was kept. Read the decision
in the llama-swap log:

```
capacity: model=<requested> evict=<what it dropped> pools=... search_nodes=... search_limited=...
matrix: model=<requested> set=<chosen> evict=[<what it dropped>] cost=<n>
```

**The defaults rank by model type**, ordered by what it costs to get each one serving
again. Every tier is overridable, and a per-model pin beats everything:

```toml
[evict_costs]
llm         = 26   # derived by default as (sum of image costs + 1), floor 20
image       = 5    # a diffusion server: `ready` is fast but the first generation is not
rerank      = 4
decision    = 4
embed       = 3
stt         = 2
tts         = 2
"tts-proxy" = 1    # a placeholder fronting a service that is already running
aux         = 3    # shorthand: sets embed/rerank/stt/tts/tts-proxy at once

[evict_costs.models]
"qwen3-coder-30b" = 100   # the house model: evicted only when nothing cheaper frees enough
"scratch-model"   = 1     # …and this one is always the first to go
```

Resolution order: a `[evict_costs.models]` pin, then the tier for the model's **type**,
then `aux` where it applies, then the built-in. Higher means costlier to evict, so
preferred to keep. Positive integers only; `0` or a value over 1000000 is rejected when
the policy is read. A pin that names no model changes nothing, so check that model's
`evict_cost` line in the `build` preview.

Two traps:

- **Pinning `llm` bypasses the derivation**, which exists so that keeping one
  conversational model beats keeping the *whole* idle image pool. Below the pool's sum
  llama-swap drops a chat model to keep image servers nothing has touched, and the build
  warns.
- **A tier is per type, not per role.** Moving a model in or out of `[roles] aux`
  changes whether it is reserved up front, not what it costs to evict.

Then `llama-matrix build --apply` and re-request the model. Costs only choose among
combinations that **already fit**, so retuning them cannot make a plan unsafe.

Two things costs cannot fix, so check them first:

- **Capacity, not policy.** If two models plus aux exceed the ceiling, no cost keeps
  both. Their `gpu` usages in the preview, summed, against the `gpu` pool, say whether
  they can ever be resident together; if not, you need a smaller quant or a bigger
  budget.
- **Recency.** Costs rank *types*, not "the model I used 30 seconds ago". Two
  equally-priced models that do not fit together still alternate. Price one above the
  other to break it.

---

## Loop 7 - Plan against a different budget (no re-measure)

`build` is pure, so re-target the ceiling without touching the GPU:

```
llama-matrix build --budget 96         # plan against 96 GB (reserve the rest)
llama-matrix build --margin 6          # more headroom for fragmentation
llama-matrix configure set budget 50   # make the reservation permanent
```

A lower budget shrinks the `gpu` pool (capacity) or the sets (matrix), so fewer models
are resident together. This is how you carve out room for other apps on the box.

---

## Loop 8 - Curate what may be resident together

By default anything that fits may be resident at once. Two optional knobs narrow that,
and they narrow different things. Neither is ever applied unless you declare it.

**`[groups]`: one member at a time.** It applies to any model type, images included:

```toml
[groups]
images = ["flux-kontext-edit", "z-image-turbo-q6k", "flux3-klein-q8"]
```

Under capacity each group is a pool `group_<name>` of 1, and each member uses 1 of it.
Under matrix it is a `g_<name>` alternation helper sized by its largest member. That
image line is usually the big one: five diffusion servers resident together is the sum
of five footprints, and grouped, at most one of them is.

**The caps: how many may be resident**, which no GB budget can say (SPEC.md describes
both):

```
llama-matrix configure set max_models_per_set 5         # at most 5 models at once
llama-matrix configure set max_cache_holders_per_set 3  # at most 3 llama.cpp servers
```

Under capacity they become the pools `models` and `caches`. Aux models and proxy
entries count against neither. Prefer `max_cache_holders_per_set` when the concern is
host RAM, since it counts the servers that hold a prompt cache; prefer a host-RAM pool
(Loop 10) over both when the store has `d_host`, because that is a measurement and the
caps are proxies for one.

**Under the matrix router, a cap makes the declaration bigger, not smaller.** Sets are
maximal by GB, so capping cardinality makes every combination of exactly the capped
size maximal: on a 14-unit roster, uncapped 208 packs, capped to 5 models **294**. And
when a roster has too many packs to enumerate, `on_overflow = "group"` (the default)
keeps those enumerated so far and warns; `"error"` refuses the build. `on_overflow`
does not apply to the capacity router, which declares no combinations.

---

## Loop 9 - Confirm the routing is live

1. **The reload.** llama-swap's log shows whether it accepted the new config. A
   rejected one leaves the old routing live while `/v1/models` keeps answering, which is
   why the liveness check after `--apply` is not proof.
2. **Under capacity, the eviction line.** llama-swap logs a decision only when it
   evicts:

   ```
   capacity: model=... evict=... pools=... search_nodes=... search_limited=...
   ```

   Request models until something must go. Its search is bounded;
   `search_limited=true` says the bound was reached on that decision.
3. **Co-residency:** `llama-matrix validate` loads the tightest combination that fits
   and reports what it occupies against the prediction.
4. **Eviction by hand:** request a large model and confirm the right ones go, aux stays,
   and occupancy stays under budget. Nothing automates this, because it is a claim about
   llama-swap's router rather than about memory.
5. **Rollback** if anything is off: restore `config.yaml.pre-matrix.bak` (it
   hot-reloads), revert the file in version control, or switch router (Loop 5).

---

## Loop 10 - Host RAM

A combination that fits the GPU can still exhaust the box. The dominant term is the
host-side prompt cache: llama.cpp holds 8192 MiB per llama-server unless `-cram`
states otherwise, and four resident LLMs can fill a 32 GB box while sitting comfortably
inside VRAM. `build` charges each model its measured `d_host` plus its prompt cache
(`-cram`, Gufo's `--cache-ram-bytes`, or `host_cache_gb` when the command states
neither).

`on_host_overflow` decides whether host RAM binds:

- `warn` (the default) reports and does not decide. Under capacity there is then no
  `ram` pool, and `build` says `host RAM not budgeted`.
- `exclude` or `error` makes it bind. Under capacity that adds the `ram` pool (host
  total less `host_margin`, the host baseline and aux) and each model's `ram` usage.
  Under matrix, `exclude` drops the sets that are over and `error` refuses the build.

A store measured without `d_host` gets no host check, and `build` says so; re-measure
to enable it.

**A GPU pool that spans VRAM and GTT** (an AMD APU, or a card whose driver maps host
RAM as GTT) serves whatever does not fit dedicated VRAM from host RAM, and no model's
solo host reading contains that. With `vram_total` in the store, the `ram` pool holds
back `max(0, ceiling - vram_total)` and the router header says how much (`# ram holds
back 11.5 GB: ...`). `measure` records `vram_total`; on a store measured before it
existed, `llama-matrix measure --box-only` records it (with the GPU pool and host RAM
totals) and loads nothing, so it needs no quiet box.

When the host side is tight, work it in this order:

1. **Read what dominates.** Under capacity, each model's `ram` usage in the preview is
   `d_host` plus its cache, so the caches stand out. Under matrix, `build --json` gives
   `host_over_shape` (what the over sets share) and `host_cram_gb` (the largest uniform
   `-cram` that brings them all under).
2. **Size `-cram` from the server's own history.** `GET /api/metrics/activity` gives
   `tokens.input_tokens` per request with `tokens.cache_tokens` beside it. Segment by
   model: a periodic health probe with 2-token prompts dominates the percentiles.
   Client-side chat logs show what a client *could* send, not what reached the server.
3. **Set it per role, not uniformly.** `-cram` is per entry. Servers that cannot fill a
   cache (embed, rerank) go to a floor; the chat models take the remainder. Rebuild after
   each change.
4. **Only then reach for `max_cache_holders_per_set`** (Loop 8). It bounds processes
   rather than gigabytes.

---

## Gufo servers

Gufo (a ROCm engine, `gufo serve <task>`) is measured by its own task:

| task | type | load trigger |
|---|---|---|
| `llm` (or a bare `gufo serve`) | llm | `POST /v1/chat/completions` |
| `asr` | stt | `POST /v1/audio/transcriptions` |
| `embedding` | embed | `POST /v1/embeddings` |
| `rerank` | rerank | `POST /v1/rerank` |
| `tts` | tts | the first voice from `/v1/audio/voices`, then `POST /v1/audio/speech` |
| `decision` | decision | `POST /v1/systemone` |

Any HTTP answer from a ready Gufo process counts as loaded. A Gufo footprint is its load
plus its shared state pool, `d_total = load + pool`, with the load kept as `load_total`
and the pool's origin as `pool_source`: `gauge` (`gufo_shared_state_bytes` on
`/metrics`) or `load_line` (`state_reserved_mib` in the `event=load_completed` line of
llama-swap's upstream log). A pool that cannot be read leaves the reading unconfirmed.
The weights-on-disk floor check does not apply to Gufo's non-llm tasks.

A Gufo LLM's prompt cache is `--cache-ram-bytes`: `off` is 0, `0` is Gufo's automatic
size, assumed at its 32 GiB cap. Gufo's task servers hold none. State the size per entry
to keep the host plan exact. On a small host this matters: a model charged a 32 GiB
cache can be larger than the whole `ram` pool, and then it runs alone, with the warning
naming the pool rather than the flag.

---

## Troubleshooting

**`build --apply` refuses, and writes nothing.** It refuses rather than guess at your
config. The error names the line:

- *llama-swap at ... is vN; `router = "capacity"` needs v267 or later.* Upgrade
  llama-swap, or set `router = "matrix"` (v244 or later).
- *model `x` has a hand-written `capacities:` (or `evict_cost:`) outside the block
  llama-matrix generates.* Delete it; llama-matrix writes those keys from
  `llama-matrix.toml`. Weight a model with `[evict_costs.models]` (Loop 6).
- *model `x` is not written as a block mapping* (a flow-style stanza, `x: {cmd: ...}`),
  or *the top-level `models:` / `routing:` is not a block mapping.* Rewrite it in block
  style, one key per line.
- *a tab in the indentation.* YAML indents with spaces; replace the tabs.
- Models sharing a YAML anchor, or a multi-document file, are refused too. Give each
  model its own stanza in a single-document file.
- *verification of the edited config failed: ...; the edit was discarded.* The re-parsed
  result differed from the original somewhere outside the generated keys. Nothing was
  written; the message names the key.

**"could not read the llama-swap version from .../api/version".** A warning, not a
refusal: llama-swap was down, is a build without that route, or requires an operator
sign-in for it. The write goes ahead. Check the version by hand against the router's
minimum, then confirm the reload in its log (Loop 9).

**A model runs alone.** It is tagged `alone` in the preview, listed in `alone` in
`build --json`, and charged every pool in full, so llama-swap serves it only by itself.
Three causes, each named by a warning:

- no usable measurement: run `llama-matrix measure` (check `failed` and
  `skipped_missing` in its `--json`);
- larger than a pool: the warning names the pool, and even alone that model may run out
  of memory; shrink it (quant, context) or raise the budget;
- unconfirmed under `on_unconfirmed = "exclude"`: re-measure to confirm it.

**A re-measure reports a unit mismatch.** When a fresh reading differs from the stored
one by exactly 2^30/10^9, `measure` says the stored figure was recorded in decimal GB,
likely by hand, and that the fresh reading is in the store's unit (this tool's GB is
2^30 bytes). Nothing to do: the fresh reading is the right one.

**`drift` lists entries after you changed nothing.** A re-measure, a policy edit or a
changed footprint moves a fresh build; the listing says which. Comments never count.

---

## Agent recipe (fully non-interactive)

```
llama-matrix setup --config "$CFG" --endpoint "$EP" --json
llama-matrix measure --json             # inspect: any failed or unconfirmed models?
llama-matrix build --json               # inspect: warnings? anything alone?
llama-matrix build --apply --json       # check applied, verified, removed_legacy
llama-matrix drift --check --json       # exit 2 when not in sync; `uncharged` lists models charged nothing
llama-matrix validate --json            # inspect: `error` positive and > margin?
```

Each step's `--json` is designed to be gated on before the next: a `failed` model has no
footprint; a warning may mean a decision is pending; a failed liveness check means the
change was rolled back.

### What to gate on

`measure --json` reports each outcome as its own key:

| key | it means | act on it? |
|---|---|---|
| `measured`, `cached`, `adopted` | ids that have a footprint (loaded, reused, or recovered from a renamed id) | no |
| `failed` | `{id, reason}`; no footprint (capacity runs it alone, matrix leaves it out) | **yes**, surface it |
| `skipped_missing` | a weight file, or a shard of one, is not on this host | **yes**, the config or the mount is wrong |
| `unconfirmed_allocation` | `{id, reason}`; the footprint may be **short**, the direction that runs out of memory | **yes**, re-measure |
| `no_empty_pool` | the pool was never seen empty, so every footprint here is a delta over something else | **yes**, quiesce and re-measure |
| `baseline_was` | the empty-pool baseline moved; an increase is what a pool that only *looked* empty produces | **yes** if it went up |
| `contended` | `{id, reason}`; something else was resident, so the footprint is **too high** | no, but re-measure to recover the headroom |
| `changed` | `{id, previous, current, previous_measured_at}`; same box, same flags, a different number | no, but at most one of them is right |
| `unverified_serving` | llama-swap could not confirm which command it ran | no, informational |
| `below_weight_floor` | the footprint is under 0.90 of the weights on disk; partial offload is a legitimate cause | no, a signal |
| `weights_unknown` | `{id, reason}`; the weights could not be totalled, so this footprint carries no floor | **yes**, a `[paths]` gap or a short shard set |
| `weights_refreshed` | stored weight totals corrected against the files on disk; costs no GPU time | no |
| `baseline`, `detected_total`, `host_baseline`, `host_total` | the box, as measured | no |

`build --json` under the capacity router:

| key | it means | act on it? |
|---|---|---|
| `pools` | each pool's size (`gpu`, and `ram`, `models`, `caches`, `group_<name>` when present) | no |
| `models` | per id: `capacities`, `evict_cost`, `basis` | no |
| `alone` | models charged every pool in full | **yes**, see Troubleshooting |
| `unconfirmed` | models planned on an unconfirmed footprint | **yes**, re-measure |
| `host_ceiling` / `host_skipped` | the host ceiling the `ram` pool came from, or why there is no `ram` pool | **yes** if you care about host RAM |
| `aux`, `aux_gpu_gb`, `aux_host_gb` | what is reserved up front | no |
| `cheaper` | per model, the cheapest other footprint this box has measured, with the tokens that differ | no, but it is where headroom is |
| `warnings` | everything the human output warns about | **yes**, read them |

Under the matrix router `build --json` reports `packs`, `heavies`, `sets`, `excluded`,
`caps`, and the host dimension: `host_ceiling` (**`null` means not checked**),
`host_over` (per set over the ceiling, decomposed), `host_over_shape` (what the over
sets share) and `host_cram_gb` (the uniform `-cram` that brings them all under).

`build --apply --json` reports `{applied, router, backup, verified, note,
llama_swap_version, removed_legacy, models, sets, unconfirmed}`. `llama_swap_version:
null` means the version could not be read; `verified: false` means the liveness check
was skipped or the endpoint was unreachable.

`build` also reads back what `validate` last recorded: an additivity error the `margin`
cannot absorb becomes a warning there too.

`validate --json` reports one co-residency reading: `set`, `combo`, `predicted`,
`measured`, `error`, `ceiling`, `margin`, and the two ways it can be void, `absent` and
`intruders`. **A non-empty `absent` or `intruders` means nothing was recorded** and
`error` measures nothing; otherwise gate on `error > margin`.

The split that matters when deciding whether to stop: `unconfirmed_allocation`,
`no_empty_pool` and a rising `baseline_was` can leave a plan that charges too little.
`contended` and `changed` can only leave one that charges too much.

---

## Cadence

- **Before a sweep, confirm the binary is current.** A store written by a newer
  llama-matrix is read partially by an older one, and the older one's `--llm` describes
  only itself. The store carries a `written_by` stamp and `build` warns when it is newer
  than the running binary; `llama-matrix --version` against the releases page costs a
  second.
- **Routine:** Loop 2 after any memory-affecting roster change, and `drift` from time to time
  (or from a timer) to catch a config that has moved away from the plan.
- **Rare:** a full `measure --force` sweep, when you suspect a stored number is stale.
- **Anytime:** `build`, `drift`, `configure list`; pure and read-only.
