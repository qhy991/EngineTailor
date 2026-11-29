# Post-DiT VAE gate: the frozen rule applied (manager, 2026-11-29T08:40Z)

**Outcome: CLOSE as stopped_incomplete.** Every branch of the frozen rule ends there. The VAE route dies at
calibration, as owner constraint 1 provides. No candidate is dispatched and no admission is spent.

- **Rule:** `evidence/VAE-GATE-RULE-20261129.md`, sha256 `8467394c…`, frozen at the owner's freeze commit
  `e7ba33d0`.
- **Data:** task `vae-gate-calibration-a` (archived at `runs/vae-gate-calibration-a/`; evidence copy in
  `evidence/vae-gate-calibration-a/`).

## Manager re-derivation (from the 44 raw evaluator outputs, not the worker's prose)

- Every `eval.json` carries the pinned evaluator sha256 `aa373924…`.
- Every e_worst / e_med recomputes from its own per-frame MSE list.

| m4, bound | P_b = max(p1, 0.065025) | N_b = min(n1, n2, n3) | K_b = k2 | B_b = √(P·N) | N_b / P_b |
|---|---:|---:|---:|---:|---:|
| worst frame | 0.065025 (p1 3.26e-5, floored) | 0.624095 (n1) | 0.110094 | 0.201449 | **9.598** |
| median frame | 0.065025 (p1 2.49e-5, floored) | 0.466466 (n1) | 0.098389 | 0.174161 | **7.174** |

## Validity

**V0–V4: true.**
- **V0:** the incumbent decode-only run reproduces the capture's frames and PCM byte for byte on m4 and s1–s6, and
  every digest line equals the reference.
- **V1:** complete.
- **V2:** every control's PCM is byte-identical.
- **V3:** n2 is far above n1.
- **V4:** k2 run twice gives byte-identical frames.

**V5: false as literally stated.** The p1 half holds (per-op rel-L2 1.0e-7 – 2.6e-6). k2's per-op rel-L2 on real m4
hidden states is 0.168–0.199% on four of the five linear shapes and 0.230% on the SDPA. The rule's band is
[0.2%, 1.5%], drawn from the ceiling probe's random-input 0.57%.

**What the rule does with a failed V:**
- The go/no-go is void, and at most one re-run follows. It may change only the dump and decode-only plumbing, and if
  it also fails a V the campaign closes (E1).
- That re-run cannot move V5. k2 is deterministic (V4), V5 was measured on real hidden states through the engine's
  own ops, and a re-run may not change controls, statistics or bands.
- So the void branch ends in **close (instrument not established)**. No GPU is spent on a re-run whose outcome is
  fixed.

## Conditions, on the measured data (V0–V4 valid)

- **C1: fails.** The criterion is N_b ≥ 100·P_b; measured 9.60× (worst) and 7.17× (median).
- **C1 is not an artifact of the manager's 100× choice.** It also fails at 10×, and at the OBJECTIVE's 3× amplitude
  (= 9× in MSE) on the median bound.
- **C2 holds:** K_b ≤ B_b on both bounds.
- **C3 holds:** K_b ≤ B_b and N_b ≥ B_b on all six 22-frame cells, both bounds.
- **Owner constraint 1 is met verbatim:** "If it cannot separate faithful from known-harm on the VAE linears with the
  same clarity the M4 metric reached, the route dies there and we close." The registered known-harm anchor
  (per-tensor int8 weights) sits only ≈ 10 dB above the 60 dB floor.

## Consequences

- `small-levers-bundle` → tested_stop (MEASURED_STOP).
- **No non-byte-identical change was admitted in stage 2.** The tip stays bit-exact, so the risk-posture change the
  owner opened was not exercised.

## Facts for a continuation (not applied; any use needs an owner recalibration, pre-registered and confirmed out of sample)

1. **The BF16 numerics are nearly invisible at frame level.**
   - k2's worst frame across the seven cells has an MSE of 0.094–0.146, i.e. PSNR 56.5–58.4 dB and an RMS error
     of ≈ 0.3–0.4 LSB.
   - That is 4.4–14× below per-tensor int8 weights on the same cells.
2. **The registered harm anchor is too weak to calibrate a 20 dB gate.** Per-tensor int8 weights on all 145 decoder
   linears give 44.9–51.7 dB worst-frame PSNR. The decoder is robust to weight precision.
3. **Frame MSE against the capture cannot rank a legitimate alternative decode against a structural harm.**
   - The upstream tile-size knob (p2 = 288 px, p3 = 256 px) gives m4 worst-frame MSE 21.8 and 40.6 (34.7 / 32.0 dB).
   - Skipping a whole decoder layer (n3) gives 22.6 (34.6 dB). They are the same order.
   - So re-anchoring on n3 would not give a clean harm metric either. A continuation needs a different harm
     definition, for example an owner-set absolute tolerance (such as an RMS of ≤ 1 LSB) or a semantic/visual
     protocol.
4. **Draw op-level class bands from real activations, not random inputs.** Real activations gave 0.17–0.23%;
   random inputs gave 0.57%.
5. **The measured ceiling stands:** C_meas 6.61% of m4 and 2.70% of p362 (`runs/vae-decode-ceiling-a/`).

## Where the artifacts are

- D6 PNGs (stock, n1, n2, k2 on m4): `~/Research/minimax-h3-external-evidence/vae-gate-calibration-a/frames/`.
- Reference latents, hook trees and builds: `~/Research/minimax-h3-vae-gate/`.
- Reference digests: `evidence/vae-gate-reference-digests.json`.
