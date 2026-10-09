# Research branch migration

This is an offline source conversion, explicitly authorized before hardware
testing. It does not qualify a runtime or publish a deployment branch.

The inventory pins **15 current remote branches and 187 archive tags** from
the research repository. **24 source candidates** cover the 13 archived target
closures and 11 current model/backend implementations. The two current GLM
local-reuse/parity names point at the same commit and share one candidate.
`main`, `base`, `public` and the retention audit remain infrastructure/history;
individual archived tasks remain immutable evidence, rather than new engines.
Every ref has an explicit disposition in [catalog.json](catalog.json).

## Prepare all candidates without a GPU

Use a source clone containing the pinned commits and archive tags. No source
scripts are executed, model weights downloaded, environments installed,
campaigns launched, remote refs changed or deployment claims created.

```bash
git clone --no-checkout https://github.com/qhy991/omoe /data/research-source
python -m orchestrate.branch_migration list
python -m orchestrate.branch_migration prepare \
  --source-repo /data/research-source \
  --output /data/enginetailor-migration
python -m orchestrate.branch_migration check \
  --packet /data/enginetailor-migration/glm52-b300-tp8-speculative
```

`--output` must be a new directory outside the public checkout. Repeating a
conversion never overwrites prior evidence. `--id <candidate>` selects one
candidate and may be repeated. A partial failure is recorded in `report.json`
and returns a nonzero exit; inspect it before choosing a new attempt directory.

Each packet contains:

- `source/`: actual transformed source, using `enginetailor.models` for mapped
  model families, with explicit transitive Python imports and source assets.
- `migration.json`: exact source ref/commit/blob, old-to-new file mapping,
  SHA256 inventory, backend/workload scope, entry module and outstanding checks.
- `original-evidence/`: original reports, old specifications and environment
  records with unchanged bytes. Their measurements qualify only their old source.
- `README.md`: the hardware validation and lifecycle handoff.

The output root also saves the exact conversion tool and catalog. `check`
verifies file hashes, original evidence, Python syntax, missing internal
imports and relocated file-path sites, using no GPU imports. Extra runtime
files, changed source or forged qualification flags fail. Python/pytest caches
are ignored. Native prebuilt binaries are excluded and must be rebuilt.
Source assets are a conservative audit envelope, not a certified minimal
runtime portfolio. Pinned third-party cells retain their original bytes.

## Continue on the actual hardware

1. Read the packet's scope and resolve every missing import, relocated path,
   dynamic external dependency and native build requirement. Verify the exact
   model revision, weight manifest, hardware/topology and dependency lock.
   A model-family branch without these facts stays a candidate, not a target.
2. Initialize controlled bring-up from the current generated `base`. Import
   the selected packet's bounded source closure into that campaign. Do not
   merge a historical research branch or reset a live campaign to this packet.
3. Review/register its trusted oracle, gate, input semantics and intake using
   the existing lifecycle. Capture a new experiment-owned original corpus.
   LLMs use real bilingual questions; VAE, action and world-model workloads
   use real images, observations or trajectories and their own quality metrics.
   An operator-only MLA bootstrap cannot stand in for a full GLM engine.
4. Run independent correctness, a damaged negative control, complete output
   review, A/A calibration, paired end-to-end measurement and graph coverage.
   Any stable positive gain may be accepted; there is no 1% integration floor.
   Use the broker on managed NVIDIA hosts and an explicit reviewed resource
   allocator on other hardware. A MetaX inspect command is not model inference.
5. Only after reviewed bring-up supplies the target's actual launch adapter
   and pinned experiment configuration, use `scripts/optimize.sh`. Its config
   cannot be fabricated by changing a model name. Final exact-tip qualification
   remains mandatory before main source promotion and `target/` publication.

The current MiniCPM campaign and its frozen inputs are independent of this
conversion. No historical answer corpus or model/backend source is added to
the generated minimal base.

See [validation.json](validation.json) for the checks actually performed and
[the candidate index](INDEX.md) for each source and remaining limitations.

## Path normalization on 2026-10-09

Issue #17 replaces machine-specific Linux home prefixes in catalog.json with
the documented $HOME notation. All source refs, file identities and dispositions
are unchanged. validation.json remains the original 2026-10-04 receipt for the
original catalog. path-normalization-20261009.json binds the original commit and
old/new catalog hashes and lists the only changed fields. This metadata edit
does not repeat source conversion or claim hardware qualification.
