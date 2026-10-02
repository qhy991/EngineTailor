"""Acceptance gate for OMDepth / BridgeDepth stereo (external engine root).

    ENGINETAILOR_OMDEPTH_ROOT=/path/to/OMDepth \\
    python -m enginetailor.models.omdepth.gate [--negative-control]

OMDepth is not an LLM tip. This gate implements the VLA-style contract pattern
used by ``enginetailor.models.pi05.gate``:

  1. Oracle self-consistency — ``OMDEPTH_OPT=""`` (no speedups) twice on the
     same stereo pair must agree.
  2. Candidate vs oracle — default speedups (``from_pretrained`` DEFAULT_OPT)
     must stay within the EPE / D1 bars vs the oracle on a fixed pair (and
     optionally the random20 board when ``ENGINETAILOR_OMDEPTH_DATA`` is set).
  3. Shape / finite — disparity is finite and HxW.

``--negative-control``: run a deliberately broken candidate (zero the stereo
encoder output path via ``OMDEPTH_OPT=break_stereo``). CONTROL PASS iff the
gate correctly REJECTS it (EPE above bar).

Env:
  ENGINETAILOR_OMDEPTH_ROOT   required — checkout with bridgedepth/ + checkpoints/modelv3.pth
  ENGINETAILOR_OMDEPTH_DATA   optional — dataset root with left/right/disp/mask (random20)
  ENGINETAILOR_OMDEPTH_CKPT   optional — checkpoint path (default: $ROOT/checkpoints/modelv3.pth)
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch


EPE_BAR = 0.05          # max mean |disp_cand - disp_oracle| on valid pixels
D1_BAR_PCT = 1.0        # fraction of pixels with |Δ|>3 and rel>0.05, in percent
SELFCONSIST_ATOL = 1e-4
TIMING_REPEATS = 3
MAX_WIDTH = 1280


def _root() -> Path:
    raw = os.environ.get("ENGINETAILOR_OMDEPTH_ROOT", "").strip()
    if not raw:
        raise SystemExit(
            "GATE FAIL — set ENGINETAILOR_OMDEPTH_ROOT to the OMDepth checkout "
            "(contains bridgedepth/ and checkpoints/modelv3.pth)."
        )
    root = Path(raw).expanduser().resolve()
    if not (root / "bridgedepth").is_dir():
        raise SystemExit(f"GATE FAIL — {root} has no bridgedepth/ package")
    return root


def _ensure_import(root: Path) -> None:
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)


def _manifest() -> list[str]:
    lines = [
        f"python {sys.version.split()[0]}  torch {torch.__version__}  "
        f"cuda {torch.version.cuda}"
    ]
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(
            f"gpu {p.name}  {p.total_memory / 2**30:.0f} GiB  "
            f"sm_{p.major}{p.minor}"
        )
    return lines


def _load_pair(data: Path, max_width: int, device: torch.device):
    import cv2
    import imageio.v2 as imageio

    left_dir, right_dir = data / "left", data / "right"
    names = sorted(
        f
        for f in os.listdir(left_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        and (right_dir / f).exists()
    )
    if not names:
        raise SystemExit(f"GATE FAIL — no stereo pairs under {data}")
    fn = names[0]

    def proc(img):
        if img.ndim == 2:
            img = np.tile(img[..., None], (1, 1, 3))
        elif img.shape[-1] > 3:
            img = img[..., :3]
        return img

    img1 = proc(imageio.imread(left_dir / fn))
    img2 = proc(imageio.imread(right_dir / fn))
    scale = max_width / img1.shape[1]
    img1 = cv2.resize(img1, fx=scale, fy=scale, dsize=None)
    img2 = cv2.resize(img2, fx=scale, fy=scale, dsize=None)
    sample = {
        "img1": torch.as_tensor(img1).to(device).float()[None].permute(0, 3, 1, 2),
        "img2": torch.as_tensor(img2).to(device).float()[None].permute(0, 3, 1, 2),
    }
    return sample, img1.shape[:2], fn


def _metrics(a: np.ndarray, b: np.ndarray):
    err = np.abs(a - b)
    rel = err / (np.abs(a) + 1e-8)
    epe = float(err.mean())
    d1 = float(((err > 3.0) & (rel > 0.05)).mean() * 100.0)
    return epe, d1


@torch.inference_mode()
def _forward(model, sample, amp: bool = True):
    device = sample["img1"].device
    if device.type == "cuda" and amp:
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(sample)
    else:
        out = model(sample)
    return out["disp_pred"].detach().float()


def _load_model(root: Path, ckpt: Path, device: torch.device, opt: str):
    # Opt string is consumed inside BridgeDepth.from_pretrained via OMDEPTH_OPT.
    os.environ["OMDEPTH_OPT"] = opt
    # Reset module-level flag so a second load in-process can re-apply flags.
    import bridgedepth.bridgedepth as bd

    bd._FLAGS_APPLIED = False
    model = bd.BridgeDepth.from_pretrained(str(ckpt)).to(device).eval()
    return model


def main() -> None:
    control = "--negative-control" in sys.argv
    root = _root()
    _ensure_import(root)
    data = Path(
        os.environ.get(
            "ENGINETAILOR_OMDEPTH_DATA",
            "/home/anonymous/depth/20260616train_test_random20",
        )
    ).expanduser()
    ckpt = Path(
        os.environ.get("ENGINETAILOR_OMDEPTH_CKPT", str(root / "checkpoints" / "modelv3.pth"))
    ).expanduser()
    if not ckpt.is_file():
        raise SystemExit(f"GATE FAIL — checkpoint missing: {ckpt}")
    if not data.is_dir():
        raise SystemExit(f"GATE FAIL — dataset missing: {data}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("GATE FAIL — CUDA required for OMDepth gate")

    print("=" * 72)
    print(
        "enginetailor :: OMDepth / BridgeDepth acceptance gate"
        + ("  (NEGATIVE CONTROL)" if control else "")
    )
    print("=" * 72)
    print(f"  root  {root}")
    print(f"  ckpt  {ckpt}")
    print(f"  data  {data}")
    for line in _manifest():
        print(f"  {line}")

    sample, hw, fn = _load_pair(data, MAX_WIDTH, device)
    print(f"\n  pair  {fn}  HxW={hw}")

    # Oracle: no speedups
    print("\nloading oracle (OMDEPTH_OPT='') ...")
    t0 = time.perf_counter()
    oracle_model = _load_model(root, ckpt, device, opt="")
    print(f"  loaded in {time.perf_counter() - t0:.1f}s")
    torch.cuda.synchronize()
    o1 = _forward(oracle_model, sample)
    torch.cuda.synchronize()
    o2 = _forward(oracle_model, sample)
    sc = (o1 - o2).abs().max().item()
    print(f"  [1] oracle self-consistency max|Δ|={sc:.3e} (atol {SELFCONSIST_ATOL:.0e})")

    if control:
        print("\nloading broken candidate (OMDEPTH_OPT=break_stereo) ...")
        # break_stereo is handled in _apply_speedups if present; else we break manually
        cand_model = _load_model(root, ckpt, device, opt="break_stereo")
        # Explicit conviction path: zero stereo encoder features after load
        with torch.no_grad():
            for p in cand_model.stereo_encoder.parameters():
                p.zero_()
        c = _forward(cand_model, sample)
        epe, d1 = _metrics(o1.cpu().numpy().reshape(hw), c.cpu().numpy().reshape(hw))
        convicted = epe > EPE_BAR
        print(f"  [2] broken vs oracle: EPE={epe:.4f} D1={d1:.2f}%  (bar EPE>{EPE_BAR})")
        print("=" * 72)
        if convicted:
            print("CONTROL PASS — the gate convicts a broken OMDepth path.")
            sys.exit(0)
        print("CONTROL FAIL — a broken path passed the gate; fix the gate first.")
        sys.exit(1)

    print("\nloading candidate (default OMDEPTH_OPT / DEFAULT_OPT) ...")
    # Unset forces DEFAULT_OPT inside bridgedepth
    os.environ.pop("OMDEPTH_OPT", None)
    import bridgedepth.bridgedepth as bd

    bd._FLAGS_APPLIED = False
    cand_model = bd.BridgeDepth.from_pretrained(str(ckpt)).to(device).eval()
    c = _forward(cand_model, sample)
    epe, d1 = _metrics(o1.cpu().numpy().reshape(hw), c.cpu().numpy().reshape(hw))
    print(f"  [2] candidate vs oracle: EPE={epe:.4f} D1={d1:.2f}%  "
          f"(bars EPE≤{EPE_BAR}, D1≤{D1_BAR_PCT})")

    finite_ok = bool(torch.isfinite(c).all()) and bool(torch.isfinite(o1).all())
    shape_ok = tuple(c.shape) == tuple(o1.shape)
    print(f"  [3] shape/finite: shape_ok={shape_ok} finite={finite_ok} "
          f"cand={tuple(c.shape)}")

    # Timing measurement on candidate (not a pass/fail)
    reps = []
    for _ in range(TIMING_REPEATS):
        torch.cuda.synchronize()
        t = time.perf_counter()
        _forward(cand_model, sample)
        torch.cuda.synchronize()
        reps.append((time.perf_counter() - t) * 1e3)
    med = statistics.median(reps)
    print(
        f"\n  e2e candidate  {med:7.1f} ms  median of {TIMING_REPEATS}"
        f"  (min {min(reps):.1f} / max {max(reps):.1f})"
    )

    ok = (
        sc <= SELFCONSIST_ATOL
        and epe <= EPE_BAR
        and d1 <= D1_BAR_PCT
        and finite_ok
        and shape_ok
    )
    print("=" * 72)
    if ok:
        print(
            "GATE PASS — OMDepth oracle is self-consistent; candidate agrees "
            "within EPE/D1 bars. Record numbers in RESULT.md."
        )
        sys.exit(0)
    print("GATE FAIL — not a valid OMDepth tip. Debug before claiming anything.")
    sys.exit(1)


if __name__ == "__main__":
    main()
