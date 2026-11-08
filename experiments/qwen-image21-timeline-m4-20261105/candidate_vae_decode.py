"""#198 round 11 candidate: VAE decode tiling configuration.

Selection + mechanism + falsifier are frozen in issue #198 comment
(issuecomment-6683090674) before any candidate arm ran.

Mechanism (mflux 0.22.0, read from site-packages):

* ``--low-ram`` registers ``MemorySaver``; its ``__init__`` sets
  ``model.tiling_config = TilingConfig()`` whenever it is ``None`` and
  ``TilingConfig.may_tile_implicitly(model)`` is true.  ``Qwen21VAE`` does not
  set ``supports_implicit_tiling``, so the ``getattr(..., True)`` default makes
  every ``--low-ram`` run use tiled VAE decode.
* ``VAEUtil.decode`` then calls ``VAETiler.decode_image_tiled`` with
  ``tile_size=512`` and ``vae_decode_overlap=8`` latent pixels (64 output px):
  a Python double loop, one ``mx.eval``+``np.array`` host sync per tile, a
  float32 copy, and cosine-ramp blending of the overlap region.
* At 1024x1024 (latent 128x128) that is 4 tiles; at 1328x1328 (latent
  166x166) it is 9 tiles, each overlap decoded twice.

Candidate ``vae-untiled`` replaces the tiling config with an explicit
no-tiling config (``vae_decode_tiles_per_dim=None``) so
``VAEUtil.decode`` takes its single-pass fallback ``vae.decode(latent)``.
The rest of the pipeline (scheduler, transformer, step-cache, qmm BM64) is
untouched, so the only difference between baseline and candidate is the VAE
decode schedule.

The patch is installed before ``CallbackManager.register_callbacks`` so the
wrapped ``MemorySaver.__init__`` runs first (installing the default tiled
config) and the candidate then overwrites it; the generated image is compared
bit-exactly against the baseline RGB.
"""

from __future__ import annotations

from dataclasses import replace

_STATS: dict = {
    "mode": "vae-untiled",
    "installed": False,
    "original_tiles_per_dim": None,
    "candidate_tiles_per_dim": None,
}


def install(mode: str = "vae-untiled", model=None) -> dict:
    """Install the candidate before ``CallbackManager.register_callbacks``.

    Returns a stats dict that the receipt records as ``candidate_stats``; the
    ``installed`` flag plus the observed ``original_tiling_config`` are the
    self-evidence that the patch actually ran (the same hygiene rule the
    #178/#190 candidates use).
    """
    if mode != "vae-untiled":
        raise ValueError(f"candidate_vae_decode only supports 'vae-untiled', got {mode!r}")

    from mflux.callbacks.instances.memory_saver import MemorySaver
    from mflux.models.common.vae.tiling_config import TilingConfig

    original_init = MemorySaver.__init__
    _STATE = {"wrapped": False, "original_config": None, "final_config": None}

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        _STATE["wrapped"] = True
        _STATE["original_config"] = getattr(self.model, "tiling_config", None)
        # Explicit no-tiling: VAEUtil.decode falls through to vae.decode(latent).
        self.model.tiling_config = TilingConfig(vae_decode_tiles_per_dim=None)
        _STATE["final_config"] = self.model.tiling_config

    MemorySaver.__init__ = patched_init

    def stats() -> dict:
        orig = _STATE["original_config"]
        final = _STATE["final_config"]
        out = dict(_STATS)
        out.update({
            "installed": True,
            "wrapped": _STATE["wrapped"],
            "original_tiling_config": (
                None if orig is None else {
                    "tiles_per_dim": orig.vae_decode_tiles_per_dim,
                    "tile_size": orig.vae_decode_tile_size,
                    "overlap": orig.vae_decode_overlap,
                }),
            "candidate_tiling_config": (
                None if final is None else {
                    "tiles_per_dim": final.vae_decode_tiles_per_dim,
                    "tile_size": final.vae_decode_tile_size,
                    "overlap": final.vae_decode_overlap,
                }),
        })
        return out

    _STATS["stats_fn"] = stats
    return stats()


def stats() -> dict:
    fn = _STATS.get("stats_fn")
    return fn() if fn is not None else dict(_STATS)
