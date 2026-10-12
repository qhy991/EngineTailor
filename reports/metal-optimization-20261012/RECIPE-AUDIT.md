# Qwen Image M4 recipe curation, 2026-10-12

This review curates s02 Opus/Astra and s03 native Astra evidence. It does not qualify source or claim accepted performance gain.

| Decision | Evidence and scope |
|---|---|
| Add mlx-row-pruning-shape-fidelity, CONDITIONAL | R22 M2-to-M1 source change completed small image but failed exact RGB. Wide unrun; selected kernel and divergence locus unknown. |
| Add metal-mpp-cooperative-operand-contract, CONDITIONAL | fc20/fc21 API faults repaired by fc22; exact-RGB execution established, speed gain not established. R28/R29 staged scratch design remains parked for missing contracts. |
| Extend metal-shader-registration-history | fc06 corrects sampled work versus enclosing spans; R14 separates host eval from construction and GPU attribution. |
| Repair existing INDEX drift | Existing shader-history recipe was a bullet rather than a registered table row. |
| Defer R01 performance recipe | Paired confirmation approved but not started at curation. Single observations do not establish stable gain. |
| Defer generic fusion, scheduling and cache ANTI recipes | R10/R12/R13/R27 and s02 timing observations lack causal attribution; no architecture impossibility or hardware ceiling established. |
| Keep exact sign-enumeration repair as campaign method evidence | R33 CPU counterexample and rational-product repair are useful validation experience, but provide no engine speed evidence; no additional optimization recipe added. |

No gate, runtime, engine, original image or measurement was changed. Schema/index audit:111 recipes,0 errors,0 warnings. Only CPU documentation validation was performed before confirmation timing.
