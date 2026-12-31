# PRINCIPLES.md - the rules llama-matrix holds to

The design commitments behind every command. If a change violates one of these,
the change is wrong (or the principle needs an explicit, documented amendment).
Compiled into `llama-matrix --llm` so an operator or agent can reason about *why*
the tool behaves as it does, not just *what* it does.

## 1. Never OOM. Over-charging is safe; under-charging is fatal.

llama-swap does not measure memory. It loads whatever the routing says fits: under the
capacity router, any combination whose charged usages fit every pool; under the matrix
router, any declared set. So the numbers it is given must never claim more room than
the box has.

- **Over-charge** (a usage too high, a pool too small, a combination left out) → safe.
  llama-swap just evicts more than strictly necessary; nothing breaks.
- **Under-charge** (a usage too low, a pool too large, a set that doesn't fit) → an
  out-of-memory crash on load.

Therefore every usage is a measured footprint rounded **up**, every pool a ceiling
rounded **down**, a model whose footprint is unknown is charged every pool in full, and
the matrix router declares **only** sets whose measured footprints sum under the
ceiling. **When in doubt, charge more.** The fit guarantee is the product's core
promise; everything else is optimization within it.

## 2. Measure reality. Never guess a footprint.

A model's footprint is read from the live GPU after it loads and its allocation
stabilizes - not estimated from parameter counts, quant, or context. An
unmeasurable model (missing weights, failed load) is **never assigned an invented
number**: the capacity router charges it every pool in full, so it runs only alone, and
the matrix router leaves it out, each with a visible reason. Guessing low risks
principle #1.

**A number sampled before the allocation finished is a guess wearing a measurement's
clothes.** "Loaded" is not a self-evident state: llama-swap reports a model `ready`
when its upstream answers HTTP, which for a lazily-allocating backend happens before
the weights are resident, and a mid-load plateau is indistinguishable from a settled
reading by inspection. So the tool obtains **positive evidence** that allocation
finished (it waits for the load-trigger to complete, then for occupancy to go quiet)
and **records whether it got that evidence** with the measurement, rather than
assuming it. What cannot be confirmed is labelled unconfirmed and surfaced everywhere
it is used - never quietly promoted to a footprint (SPEC.md, allocation confirmation).

## 3. Flexibility first. Permit everything that fits.

By default every model is an independent unit and **every combination that physically
fits is allowed**: the capacity router is given pools and usages and may load any
combination within them, and the matrix router declares every maximal set. Nothing is
artificially forbidden. The goal is: *any model within the memory budget stays loaded
until a request needs its space.*

Narrowing that is always **opt-in**, never the default, and there are two doors:
`[groups]` keeps one member of a group resident at a time, and `max_models_per_set` /
`max_cache_holders_per_set` cap how many may be resident at once. Both trade
flexibility for a tighter plan, which is safe in the direction that matters (#1) and is
the operator's call, not the tool's.

## 4. Collapse a model with itself, never distinct models (by default).

Two config entries pointing at the **same weight file** are one model wearing two
names (a `-nothink` runtime twin, an alias with different sampler flags). The matrix
router makes them **one logical unit**, emitted as a `(a | b)` alternation and sized by
the largest member: the matrix has to be safe for whichever one is loaded. The capacity
router charges each entry its own footprint, which is exact, since each is its own
process when loaded.

Two *different* quant files are two units, each at its own measured footprint. They
are different weights that happen to share a lineage, and nothing physical stops a
box holding both. Merging them is a judgement about how you want the box used, not a
fact about memory, so it is opt-in through `[groups]`: the same door that groups
genuinely distinct models (#3), and the same one that keeps an image pool to one server
at a time.

## 5. The live config is written in exactly one place, and stays the operator's.

`measure` touches the GPU but never writes `config.yaml`. `build` is pure and writes
only its output file. Only the apply step (`build --apply`) changes the live llama-swap
config: always after a version check and a backup, always followed by a liveness check
with rollback. One writer, one audited path.

The config is the operator's file, so that writer edits it **by YAML structure** and
touches nothing it does not own: the `routing.router` subtree and the generated keys at
the end of each model stanza, each under a marker comment. Comments, blank lines,
quoting, key order and every other block survive byte for byte, and the result is
re-parsed and compared with the original value for value before it is written. Where
the structure is ambiguous (a hand-written generated key, a flow-style stanza, tabs, a
shared anchor) it refuses rather than guesses.

## 6. Safe caching: extra work beats wrong reuse.

A measurement is keyed by a hash of only the launch flags **known** to affect the
footprint (a conservative strip-list of known-irrelevant flags is removed; the
rest is hashed). The failure direction is deliberate: an unlisted-but-irrelevant
flag change causes at most a harmless *re-measure* - never a *wrong cache hit*,
which would under-charge the plan and could OOM (#1). When unsure whether a flag
affects memory, it stays in the hash.

## 7. Fail loud. Never silent.

Every boundary condition surfaces:
- No GPU sensor and no configured budget → **error** telling you how to set one,
  never a guessed budget.
- A model that won't load → recorded as `FAILED` with a reason; the plan names it
  (charged in full and run alone under capacity, a `# NOT measured` note under matrix).
- A model larger than a pool → charged in full, with a warning naming the pool.
- A llama-swap too old for the router → `build --apply` refuses; a version it cannot
  read → a warning, never silence.
- A roster with too many packs to enumerate (matrix router) → the tool **never emits
  an invalid block**; it warns loudly and applies the configured overflow strategy (or
  refuses).
- A truncation, sampling, or reduction the tool performs → logged, in both human
  output and `--json`.

## 8. Two phases, two side-effect profiles.

`measure` is stateful, slow, and churns the live GPU (it evicts warm models), and so
is `validate`, which shares its guarantees (lockfile, one loader at a time).
`build` and `drift` are pure, fast, and safe to run anytime. They are separate subcommands with
separate guarantees, and the incremental measurement cache means a full sweep is
rare. Never entangle them.

## 9. Machine-readable by default, human-readable by courtesy.

Every command supports `--json` for scripting and agents; human output goes to
stdout and progress/errors to stderr so a `--json` pipe stays clean. The tool is
built to be driven by a person *and* by an LLM/agent - see `WORKFLOWS.md`.

## 10. Docs are load-bearing.

`README`, `ARCHITECTURE`, `SPEC`, `WORKFLOWS`, `ROADMAP`, and this file are compiled
into `--llm`. A behaviour change ships with its doc change in the same commit. When the
code and `SPEC.md` disagree, the code wins and the doc is the bug - fix the doc.
The test: *could a fresh operator or LLM run this tool correctly from `--llm`
alone?* If a change would make them guess or fail, the doc isn't done.

## 11. General, not personal.

llama-matrix targets *any* llama-swap deployment: any model roster, any backend
mix (llama.cpp / stable-diffusion.cpp / whisper.cpp / …), any GPU or unified-memory
box, containerized or native. Nothing about one operator's hardware, hostnames, or
model list is baked into the tool - it is discovered, measured, or configured.

## 12. llama-swap decides; llama-matrix supplies the numbers.

Routing is llama-swap's job: which model to load, which to evict, when to queue. The
tool does not second-guess it or run a scheduler of its own. What llama-swap cannot do
is measure what each model costs on this box, and that is the whole of llama-matrix's
contribution: measured footprints, pools sized from a ceiling the operator controls,
rounding that only ever errs towards charging more (#1), and eviction costs that encode
the operator's priorities. Everything the tool writes is a number llama-swap reads, in
llama-swap's own schema, so the operator can read, check and override it with the same
documentation llama-swap already has.
