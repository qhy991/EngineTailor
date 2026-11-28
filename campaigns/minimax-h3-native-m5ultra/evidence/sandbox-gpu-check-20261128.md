# Sandbox GPU check (manager, 2026-11-28): stock s1-establish under the stage-2 run profile

Pinned stock baseline build (binary `8040a0c6…`). Each run is one fresh process under the GPU lock, judged by
`gate.judge_cell` against the frozen capture.

| run | real s | exact | suspicious lines | escapes |
|---|---:|---|---:|---:|
| traced | 51.79 | False | 1 | 0 |
| traced-2 | 52.45 | False | 1 | 0 |
| final-1 | 53.09 | False | 1 | 0 |
| final-2 | 53.56 | False | 1 | 0 |
| plain | 41.90 | True | 0 | 0 |
| final-check final-1 | 42.79 | True | 0 | 0 |
| final-check plain | 43.20 | True | 0 | 0 |
| final-check final-2 | 43.32 | True | 0 | 0 |

## What the first pass showed

The first-pass rows (traced, final) ran before the fixes.
- Every frame and the PCM were already byte-identical.
- But each run was about 25% slower (+2.8 s text encoder, +4.7 s audio VAE, +2.6 s video VAE) and logged
  "Error creating directory".

A kernel file-write trace (`log stream`, sandbox reports) found the two causes:
1. Metal tries to update its shader cache under `$DARWIN_USER_CACHE_DIR/com.apple.metal`, and failing is slow.
   - Setting `MTL_SHADER_CACHE_READ_ONLY=1` (both arms, `runner.SANDBOX_ENV`) removes the penalty and adds no write
     permission. Both arms read the same warm cache, as production does.
2. MPSGraph creates package directories under `$DARWIN_USER_TEMP_DIR/com.apple.MetalPerformanceShadersGraph`, ignoring
   `TMPDIR`. They are always empty.
   - That subpath is the only system path a run may write.
   - The runner empties what a run created after every run. Anything other than an empty directory makes the run
     non-exact (candidate) or an error (baseline).

Also observed: 91 attempted creates in the build tree with a null name. A plain run leaves the build tree unchanged,
so these fail harmlessly and stay denied. TreeGuard enforces this too.

## Final profile

- Rows "final-check": two sandboxed runs plus one plain.
- Byte-identical: yes. Suspicious lines: 0. Escapes: 0. Scratch leftovers: none.
- Times: sandboxed 42.79 s and 43.32 s against plain
  43.20 s, so no measurable overhead.

## Mach allow-list

- Union of two traced runs: 13 names, `runner.MACH_ALLOW`.
  `com.apple.CoreServices.coreservicesd`, `com.apple.MTLCompilerService`, `com.apple.analyticsd`, `com.apple.cfprefsd.agent`, `com.apple.cfprefsd.daemon`, `com.apple.diagnosticd`, `com.apple.distributed_notifications@Uv3`, `com.apple.logd`, `com.apple.system.notification_center`, `com.apple.system.opendirectoryd.libinfo`, `com.apple.system.opendirectoryd.membership`, `com.apple.tccd.system`, `com.apple.windowserver.active`.
- The always-last LaunchServices regex denied `com.apple.lsd.mapdb`, `com.apple.lsd.modifydb` during the trace. The runs were
  still byte-identical with no slowdown, so no read-only exception is needed: `MACH_READONLY_EXCEPTIONS` is empty.
- Under the deployed allow-list:
  - `NSWorkspace openURL` fails and no app launches;
  - `/usr/bin/open` cannot be exec'd;
  - writes to `~/Library/LaunchAgents` are denied.

Evidence directories: `~/Research/minimax-h3-sandbox-check-20261128`, `-cache-20261128`, `-final-20261128`.

## Re-check with the deployed profile (adds `(deny hid-control)`, the pinned `MACH_ALLOW` constant)

`~/Research/minimax-h3-sandbox-final2-20261128`:

| run | real s | exact |
|---|---:|---|
| final-1 (sandboxed) | 43.01 | True |
| plain | 43.05 | True |
| final-2 (sandboxed) | 43.11 | True |

All three runs had no suspicious lines, no escapes and no scratch leftovers.
