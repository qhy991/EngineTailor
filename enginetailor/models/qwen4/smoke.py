"""Structural smoke for the pinned Qwen4-35B-A3B-FP8 / oMLX lane.

CPU only, no weights, no server: it checks the lane's frozen contract against
the checkout it is running in, so a drifted constant, a broken capture pin or a
missing served-config flip fails here in a second instead of an hour into a
measurement.  It is the module the qwen4 ``GATES`` entry names as
``smoke_module``, so the campaign merge and promotion paths run it on every
merged tree.

The lane is an external runtime integration and imports nothing heavy, so this
smoke needs no optional-dependency skip list: every import in the package is
standard library, and a missing one is a real failure.
"""

from __future__ import annotations

from enginetailor.models.qwen4 import contracts
from enginetailor.models.qwen4.runner import agreement


def main() -> int:
    try:
        if not contracts.ARMS:
            raise RuntimeError("no arms are declared")
        if set(contracts.CHECKPOINTS) != set(contracts.ARMS):
            raise RuntimeError("every arm must resolve to a checkpoint")
        for arm in contracts.ARMS:
            checkpoint = contracts.checkpoint_for(arm)
            if not checkpoint.revision or len(checkpoint.revision) != 40:
                raise RuntimeError(f"arm {arm!r} has no immutable 40-hex revision")
        if contracts.checkpoint_for(contracts.MTP_OFF_ARM) is not contracts.CHECKPOINT:
            raise RuntimeError("both arms must share the one pinned checkpoint")
        if contracts.checkpoint_for(contracts.MTP_ON_ARM) is not contracts.CHECKPOINT:
            raise RuntimeError("both arms must share the one pinned checkpoint")

        # The checkpoint the lane verifies is the pristine ``qwen4_moe`` snapshot;
        # the served directory differs only by a config.json whose model_type is
        # flipped so oMLX's ``qwen4_exp`` path claims it.  A drift in either name
        # would serve a checkpoint the gate never verifies.
        if contracts.CONFIG_MODEL_TYPE == contracts.SERVED_MODEL_TYPE:
            raise RuntimeError("the served model_type must differ from the pristine one")

        # The frozen full-attention layout: every fourth layer is full attention.
        synth = ["linear_attention"] * 40
        for index in range(3, 40, 4):
            synth[index] = "full_attention"
        if contracts.full_attention_layers(synth) != tuple(range(3, 40, 4)):
            raise RuntimeError("full-attention layer arithmetic changed")
        if contracts.full_attention_layers(synth) != (3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
            raise RuntimeError("the frozen full-attention set moved")

        if len(contracts.WINDOW_IDS) != len(contracts.WINDOW_TOKENS):
            raise RuntimeError("window ids and token counts disagree")
        if contracts.WINDOW_TOKENS != (1024, 4096, 16384):
            raise RuntimeError("the frozen tier set changed")
        if contracts.MAX_TOKENS != 128 or not contracts.IGNORE_EOS:
            raise RuntimeError("the frozen decode envelope changed")

        # The server command is part of the contract, and --no-cache is
        # load-bearing: every window must start from a cold cache.
        runtime = contracts.runtime_from_env(
            {
                "ENGINETAILOR_QWEN4_MODEL_ROOT": contracts.DEFAULT_MODEL_ROOT,
                "ENGINETAILOR_QWEN4_PORT": str(contracts.DEFAULT_PORT),
            }
        )
        argv = contracts.server_argv(runtime, install_pin=False)
        for required in ("serve", "--model-dir", "--headless", "--no-cache", "--base-path"):
            if required not in argv:
                raise RuntimeError(f"server command is missing {required!r}")

        # The settings pin is part of the contract too: a drifted settings.json or
        # model_settings.json would change what the served path produces, so the
        # smoke verifies both source files against their pinned content addresses.
        pin_dir = contracts.omlx_pin_dir()
        for name, digest in (
            (contracts.OMLX_SETTINGS_PIN_FILENAME, contracts.OMLX_SETTINGS_PIN_SHA256),
            (contracts.OMLX_MODEL_SETTINGS_PIN_FILENAME, contracts.OMLX_MODEL_SETTINGS_PIN_SHA256),
        ):
            source = pin_dir / name
            if not source.is_file():
                raise RuntimeError(f"the oMLX settings pin is missing: {source}")
            actual = contracts.sha256_file(source)
            if actual != digest:
                raise RuntimeError(f"oMLX pin {name} SHA-256 mismatch: {actual} != {digest}")
        if contracts.expected_tier_line() != f"{contracts.OMLX_PINNED_GUARD_TIER} (guard off)":
            raise RuntimeError("the pinned guard tier line changed")

        # The capture pin is allowed to be a placeholder: the gate fails closed
        # on it, but a structural smoke must still run while the capture is being
        # produced.  When it is pinned, the artifact must actually verify.
        pin = contracts.CAPTURE_SHA256
        if not pin or pin == "PENDING_SUBSTRATE":
            capture_state = "unpinned"
        else:
            capture = contracts.load_capture()
            if set(capture["windows"]) != set(contracts.WINDOW_IDS):
                raise RuntimeError("the frozen capture does not hold the frozen windows")
            capture_state = "pinned"

        overlap = agreement(["a", "b", "c"], ["a", "x", "c"])
        if overlap["matches"] != 2 or overlap["top1_percent"] != 200.0 / 3.0:
            raise RuntimeError("top-1 agreement arithmetic changed")
        try:
            agreement(["a"], ["a", "b"])
        except ValueError:
            pass
        else:
            raise RuntimeError("agreement must reject length mismatches")

        print(
            "SMOKE PASS: qwen4 lane "
            f"arms={len(contracts.ARMS)} windows={','.join(contracts.WINDOW_IDS)} "
            f"tokens={','.join(str(t) for t in contracts.WINDOW_TOKENS)} "
            f"precision={contracts.PRECISION} capture={capture_state} "
            f"revision={contracts.REVISION[:12]}"
        )
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"SMOKE FAIL: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
