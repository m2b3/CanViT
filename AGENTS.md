# CanViT: guide for contributors and coding agents

`CLAUDE.md` is a symlink to this file.

Build software that is beautiful to read, difficult to misuse and easy to build
upon. The README is the product contract: what CanViT is, how to use it, and
what it reproduces. This file holds enduring engineering principles and the
conventions that are easy to get wrong, not work status or a catalog of
implementation details.

Coding agents do much of the development here and are among the code's main
readers. Design the tree, the APIs and the commands for how agents read, edit
and operate software.

## Layout

- `canvit-pytorch/`: the Python distribution `canvit-pytorch` (import
  `canvit_pytorch`). Public model classes are exported at the package top
  level and implemented in `.model`; subsystems are
  verbs: `canvit_pytorch.pretrain`, `.specialize` (probes, fine-tuning),
  `.evaluate` (benchmarks), `.viz` (recorded rollouts and viewpoint paths
  for the page and slides, and the model exported to run in the browser). Docs in
  `canvit-pytorch/docs/`; SLURM job scripts in `canvit-pytorch/slurm/`.
- `canvit-pytorch/tpu/`: a separate uv environment for ImageNet-1k
  fine-tuning on Cloud TPU (exact torch/torch_xla pins).
- `canvit-mlx/` and `canvit-nnx/`: native model packages with the same public
  model concepts and channels-last images. Each has its own uv environment.
  `canvit-nnx` also trains: ImageNet-1k fine-tuning (`canvit_nnx.specialize`)
  and COCO detection (`canvit_nnx.detect`), on the code they share in
  `canvit_nnx.training`.
- `canvit-core/`: framework-independent architecture definitions and shared
  checkpoint and preprocessing code. Backend packages depend on it.
- `canvit/`: the PyPI placeholder linking to the backend packages and homepage.
- `tests/backends/`: cross-framework contract tests; checkpoint conversion
  commands live in `tools/`.
- `site/`: the project page, published to https://m2b3.github.io/CanViT/ by
  `site/deploy.sh` as the single commit of the `gh-pages` branch.
  `site/record_bundles.sh` records its data with `canvit_pytorch.viz`;
  `site/check_paper_numbers.py` checks its numbers against the paper's
  generated macros. `site/AGENTS.md` holds the site's own conventions.
- `paper/`: the NeurIPS 2026 paper. `paper/latex/` holds its sources, `paper/exports/` the figures and data
  they read, `paper/exporter/` the pipeline that writes them from evaluation results (a uv project that
  depends on `canvit-pytorch/`). `paper/AGENTS.md` holds the paper's conventions.
- `poster/`: the NeurIPS 2026 landscape poster (`poster/build.sh` builds `poster/poster.typ` and poster-scaled
  figures from `paper/exporter/`, `paper/exports/`, and `paper/latex/`).
- `baselines/`: the paper's baselines, each its own uv project and never
  published: `adaglimpse-nnx/` (AdaGlimpse's architecture in JAX/Flax NNX,
  tested against AdaGlimpse's own code) and `gfnet-adaptivenn/` (GFNet's and
  AdaptiveNN's released models measured with their code). Nothing outside
  `baselines/` imports from it; third-party code and checkpoints are fetched,
  pinned by commit and checksum, never copied in.
- `.github/workflows/release.yml`: PyPI releases use
  `<package>-v<version>` tags matching the package's `pyproject.toml`.

A fact, constant or URL lives in one place and everything else points to it.

Place and name things by meaning, never by convenience.
A fact's home is the module whose name says what the fact is about: the path
a reader who has never seen the code would guess before searching. When no
such module exists, create it. The convenient alternatives (the module the
consumers already import, the file that needs no new import, the class that
happens to be nearby) make the edit easy and the design wrong, and every
later reader pays for it. If the reason for a placement, a name or an API is
about effort or about the current import graph ("already imported",
"closest", "avoids a new file"), the reason is the defect: stop and find the
right home.

Hardcoded copies of facts violate DRY. Facts about a
component (a policy's abbreviation and description, a checkpoint's geometry)
live in the component's own definition, and consumers read them from there; a
dict keyed by component names in some other module is a second copy that goes
stale without an error. The same holds for defaults: one declaration,
imported everywhere else.

Remove obsolete code, dead code, and code that the paper and its ablations
neither use nor reference. The released checkpoints and
the demos built on them count as uses; git history keeps what is removed.

## Design

Fight inconsistencies.

Aim for code that is obviously correct from its structure, not merely code
with no obvious defects. Types, names and assertions should carry as much of
the correctness argument as possible; review is the last line of defense.
Write for capable engineers: simplicity means fewer concepts and fewer ways to
get something wrong, not avoiding powerful language features.

- Keep computation in small, typed, pure functions where possible; isolate
  side effects at explicit boundaries.
- Seek the abstraction that makes a whole class of code unnecessary. Judge it
  by the code it eliminates and the future changes it makes straightforward.
  Avoid both repetitive plumbing and speculative generality.
- Challenge necessity first. Prefer deleting over simplifying, simplifying
  over optimizing, and optimizing over automating. All else equal, less code
  is better; the structure that remains should be beautifully designed.
  Leave sound code alone.
- Make invalid states unrepresentable: frozen dataclasses whose construction
  establishes invariants, `Literal` or enums for closed vocabularies,
  jaxtyping or asserted shapes for tensors, and the same checks when loading
  configs and checkpoints.
- Be suspicious of boolean switches, optional fields that only matter
  together, and modes that multiply branches. Model distinct alternatives as
  alternatives; do not force facts that coexist into an either-or type.
- Match closed vocabularies exhaustively (`match` with `assert_never`) so a
  new case forces a decision. Put shared behavior with the type that owns it
  instead of repeating the match in every consumer.
- Check whether a constraint is self-imposed before building a workaround.
  Fix the design that produces recurring defects, not only their symptoms.
- One canonical path through each operation. Every option, fallback and
  compatibility layer needs a concrete reason to exist. Missing or unexpected
  input fails loudly; no silent defaults.
- Generated code, tables and documentation derive from authoritative
  definitions, never from brittle parsing or another hand-maintained copy.

## Names and structure

A misleading name, type, module boundary or nesting is a defect. Fix it
rather than teaching readers to remember the exception.

- Name concepts precisely and judge a name by its full import path. Brevity
  must not erase meaning; spelled-out names beat paper symbols. A shorter
  name is not better: a rename must leave the name at least as
  self-explanatory as before (`PositionAwareStandardizer`, not
  `Standardizer`; `enable_reads`, not `reads`).
- Code uses the paper's names for what the paper describes ("Canvas
  Attention Read", "glimpse", "viewpoint", "canvas patches", "recurrent CLS
  token", `q_map`/`ln_q` as in its pseudocode). Have the full paper
  (arXiv:2603.22570, pseudocode in its appendix "Canvas Attention pseudocode") in context before editing
  anything it describes.
- Make ownership and dependencies clear from the file tree and public APIs.
  Group by concept and nest subpackages as the concepts require; short files
  are fine. Do not split or combine files merely to meet
  a size or directory convention.
- Everything sits precisely where it belongs, at whatever depth that takes,
  not where it is convenient to put it. A planned module tree is provisional:
  when understanding improves, move things and update the plan.
- The import graph is part of the architecture. The core model depends on no
  subsystem; move a misplaced responsibility rather than reaching into another
  package's internals.
- Keep public APIs consistent: names, argument conventions, return shapes and
  error behavior should carry the same concepts across backends.
- Define record vocabularies precisely (checkpoint configs, Hub model cards,
  web bundle manifests): what each field means, who writes it, and under what
  conditions.
- Visualizations must actually show what they purport to show; a misleading
  visualization is the worst outcome.
- Tag schemas and formats with unique identifiers such as UUIDs, never with
  `v1`, `v2`: agents working independently could each create a `v1` or `v2`
  with completely different meanings, and such labels are not searchable.

## Economy and clarity

Codebase size matters, including the tokens needed to understand it. Every
line should earn its place; compactness comes from good design, not cryptic
spelling.

- Measure reading cost on production source, tests and maintained docs
  separately (`tokei -f`), excluding lockfiles and generated copies, and use
  it to find unnecessary concepts and repetition.
- Each fact has one authoritative home. Deduplicate concepts as well as text;
  finding differently worded copies requires reading, not only searching. A
  routine change should not require synchronized edits across the tree.
- Docs, cards and comments name a value by pointing to its owner (a config,
  a recorded result, a generated table) or are generated from it with a check
  that fails when they diverge; hand-typed copies go stale.
- Never refer to anything by its position: not "item 5", "step 3" or "the
  second option", and not a paper's rendered section, table or figure number,
  which shifts when one is added. Name the thing, or cite its LaTeX label.
- Delete ceremony, redundant wrappers, obsolete paths and unnecessary
  comments. Comments explain a non-obvious reason, invariant or limitation.
  If an explanation needs many caveats, reconsider the design first.
- Write plain, direct prose. Fix false claims immediately. Avoid unsupported
  guarantees, invented distinctions, stale counts and copied defaults. Keep
  historical explanations in commit messages.
- Do not add AI rewrite markers or original-text preservation blocks to documentation.
- Say what a thing is and does; never praise its design. Phrases like "the
  one source of", "single source of truth", "the canonical", "the one loop"
  in docstrings, comments or docs are self-congratulation, not information.
- Name things by what they are, without counting: a scene is "A ferry", not
  "A ferry, one smooth path". Write "a" or "the", not "one", and give a
  number only when the number is the point.
- Never write counted parallelism (a counted tricolon): phrases set side by
  side, each built on a count, such as "one X, one Y, seven Z" or "two A, one
  B". It is a slogan device that replaces a description; say what the thing
  is or shows.
- Flag doubts and unresolved issues with a localized `XXX`, `TODO` or `FIXME`
  beside the relevant code, saying what the concern is.

## Agent interaction

- Make the file tree, module graph, names and types teach the design. A
  reader should find an operation's owner and correctness argument without
  loading the whole repository.
- Command-line entry points are tyro dataclass configs, so help text and
  defaults come from the definitions that drive execution. Results go to
  files or stdout; diagnostics go to logging.
- Errors name the operation, the affected identity (path, checkpoint, step)
  and the observed evidence. Preserve the original cause and make uncertainty
  and recovery options explicit. Catch exceptions to add context, clean up,
  retry a transient failure or handle a system boundary; never hide a failure
  behind a plausible default.
- Put durable learning in its home: an invariant enforced in code, this
  guide, or a `TODO` beside its owner. Avoid parallel manuals and handoff
  narratives.
- Record a rule in a guide as it was given, with no examples or extensions
  of your own; a guide records what is true, no more specific than it has
  to be.
- This repository is public, and what is pushed stays in its history. Guides,
  plans and notes state rules and decisions in clean words, never as pasted
  quotes of the authors' messages, and carry nothing from private sources.
- `AGENTS.md` files hold rules that stay true for anyone working here.
  Anything personal, specific to one event or person, likely to change or go
  stale, or unfit as a general rule stays out of them, in an agent's private
  memory. A directory that belongs to one event, such as a talk's, has its own
  `AGENTS.md` for that event's guidance.
- Test interfaces as a user meets them: a fresh process, the installed
  package outside this checkout, released checkpoints from the Hub.
- Usage examples load pretrained checkpoints from Hugging Face.

## Working method

- Start by reading the architecture: `uv run pypatree`, then the code. Reading
  is the first resort, not a response to getting stuck.
- Before changing a workflow, trace its entry points, callers, ownership and
  failure paths, and read the surrounding code in full. A symbol search does
  not replace reading.
- Trust no claim merely because it appears in code, documentation, an agent
  summary or this file. Verify important assumptions against the
  implementation and evidence. Check pinned dependency source or official
  documentation for external behavior.
- Distinguish observations, guarantees and hypotheses. A log describes one
  run, not universal behavior.
- Favor decisive simplification over patches around a bad abstraction.
  Rename, reorganize or rewrite when justified, in small coherent commits.
- A file you touch leaves clean. Fix every defect you see in it, however
  small it looks: a vague name, a comment that narrates or misleads, a
  docstring that restates the signature, dead code. If that means rewriting
  the file, rewrite it.
- Every install instruction a user reads (cards, READMEs, docs, slides)
  uses `uv` (`uv add`, `uv run`), never `pip`.
- People use the released packages. Each version on PyPI loads the Hub repos
  it names at their `main` revision, so at every moment every live release
  must load what the Hub serves, and no release may ship that cannot. Plan the
  order before changing either side: a new checkpoint format goes to new
  repos, or to an existing repo's `main` only once a release that reads it is
  out and a tag marks the old revision for older releases (the card says
  which versions read which revision).
- A change that reaches package users lands with its entry under
  "Unreleased" in that package's `CHANGELOG.md`: breaking changes marked, and
  the Hub steps the release must be followed by, in order.
- The code is clean for the users to come. Where an existing user would hit
  a break, fail fast with an error that says why and what to do; that code
  lives in `canvit_pytorch.legacy`, reached only when a load or lookup fails.
  One-time migration code (format converters, republish scripts) is deleted
  once its migration is done; Git keeps it. The libraries carry no other
  backward compatibility.
- Republish checkpoints of any backend (PyTorch, NNX, MLX) as needed, under
  the ordering above; each republished checkpoint is verified by loading it
  and comparing outputs with the old code.
- Hub model cards and everything else published are deduplicated and
  consistent. They are generated from the modules that
  own their facts; a card is never edited by hand on the Hub. The main pages
  (website, READMEs, pyproject) say that CanViT means Canvas Vision
  Transformer.
- CanViT and its probes are published separately, never fused in one graph.
- Judge everything by leverage per line, tests included. A test earns its place by catching a plausible defect that
  nothing else would: a paper invariant, a numerical equivalence, a released
  checkpoint that must keep loading. Vacuous tests (restating the code) and
  brittle ones (pinning internals) go.
- Review beyond the initial checklist: read the complete changed path for
  contradictions, missing prerequisites and assumptions.
- Fix issues as you find them, including other in-scope instances and the
  design that produces them.
- Record enduring rules here at the level they apply; keep specific
  constraints beside the code they constrain.

## Commands

From `canvit-pytorch/`:

```bash
uv sync --all-extras   # a plain `uv sync` is exact and removes the extras
uv run pypatree        # module tree, a good first look
uv run just            # lint, typecheck, test
```

## Conventions that are easy to get wrong

- Viewpoint centers are `(row, col)` in `[-1, 1]`, matching tensor indexing,
  not Cartesian `(x, y)`; scale `s` is the crop's half side, so a glimpse
  covers `s²` of the scene.
- The released models' glimpse size, scene size and canvas grid are
  `hub.repos.RELEASED_*`; read them from there.
- Never read out the raw canvas; always the layer-normalized canvas.
- The canvas never acts: it is memory. A policy chooses viewpoints; EG-C2F chooses the tile where the segmentation
  read out from the canvas is least certain, so the canvas guides that choice (the paper's "guide viewpoint
  selection"). Never write that the canvas picks, chooses, looks or decides.
- An active-vision model's observer (instantaneous vision and memory) and its policy (action selection: where and at
  what zoom to look next) are distinct; CanViT is an observer, pretrained without a policy. "Action" means action
  selection, nothing broader.
- Policy-agnostic pretraining is not opposed to training observer and policy jointly: a policy-agnostic observer can
  initialize joint training.
- `torch.compile`: call `model(x)`, never `model.forward(x)`, which bypasses
  the compiled wrapper.
- Numbers reported anywhere (README, site, papers) come from saved evaluation
  outputs, never typed by hand.
- The paper is accepted; anonymization is no longer needed.

## Git

Never `git add -A` or `git add .`; stage files by name and read the staged
diff before committing.

A commit message is public and permanent. Its subject is one line of at most
72 characters saying what changed, prefixed by its area when that helps
(`rl:`, `exporter:`, `canvit-nnx:`). A body is for a reason the diff cannot
show, in a few plain sentences. A message never lists every edit, recounts how
the change was made, quotes or credits a person, names a private repository,
host or run, or refers to anything by its position.
