# Clef image-request interface integration

Issue: #121. Source interface integration, not a new optimization or hardware qualification.

The integration transplants `997f656d` and the laptop-only `1d19a711` onto the current dual-chip main source. It does not merge their base-projection ancestry. The protected reference, chip selector, A04, m4a012 and engine construction remain unchanged.

Image requests accept one to four local absolute paths or image data URLs. Their tokens share the existing 4096-token limit. Output retains the encoded request and probabilities without pixel arrays. Text requests retain the original model record and output schema.

The v2 image manifest owns one common row inventory and separate frozen stock-output pins for M1 Pro and M4. Image at-risk checks enforce the guard on both chips. The existing M4 waiver remains restricted to text. The image judge, corpus reader and manifest use the canonical source-protection policy.

## Verification

- Independent reviewers approved implementation `751c7599` and final source `728c3a80`. They verified unchanged model/reference bytes, both source manifests, the chip-specific output pins, text serialization and image guard scope.
- Mac mini CPU execution of the focused request, execution-binding, registration, request-boundary and task-contract checks passed 132 tests and 28 subtests. The M1-only archived-binding assertion was checked separately with its intended `ENGINETAILOR_CLEF_FRONTIER=a04` selection; all four execution-binding checks passed.
- Isolated unit fixtures now supply their own clock and final-verifier context and explicitly simulate GPU/CPU dispatch. Production deadlines and final-gate authority were not modified.
- CPU smoke passed on the Mac mini with its installed macOS 15.0 SDK. Directly absent `mlx_vlm` and `coremltools` are now recognized as optional Apple target dependencies; broken installed packages still fail. All five smoke regression checks passed. On a host without MLX, the 73 Clef unit checks report 70 pass and three explicit platform skips; the native-MLX CPU run executed those array checks.
- The laptop's historical image qualification at exact source `1d19a711` reports PASS on all 48 rows. The output, runtime, probes and comparison files were independently rehashed and matched that receipt. This is historical evidence for that source, not a qualification of the current integration commit.
- A wider test attempt also exposed existing reassessment tests requiring external historical artifacts and old deadlines, plus an unrelated request-cap assertion. Those tests were not treated as passed or repaired by changing experiment state.

No model, GPU, ANE or performance run was performed for this Clef integration. M4 vis009 is not selected by this change. The original historical branches, issues and qualification records remain intact. Current exact-commit image hardware qualification remains unverified.

GitHub Actions did not start either PR job because the account's Actions budget prevents further use. Hosted CI is unverified; the local checks above are separate evidence.
