# M6 controlled Registry live gate

- Observed: `2026-08-09T12:11:55Z`
- Result: `PASS`
- Repository HEAD: `3fbf0404d53fa9db931db568a890306837273e6a`
- Test source SHA-256: `988e3d206246ceb42126af92b491c9468b9ada57e09325851d72ecf0f2da2035`
- Export publication source SHA-256: `8026eb30820c514f1380652e509d486b2e69b0d4307d7eee9a52212ba0e417e1`
- Supply-chain contract SHA-256: `39d6446b78cbd6a7c093e9abb9b8886e680cc38e308b848c1f6215602d6a4e5b`

Command:

```bash
PYTHONNOUSERSITE=1 OMOE_RUN_REGISTRY_LIVE=1 \
  $HOME/miniconda3/envs/sglang/bin/python \
  -c "import sys; sys.path.append('/usr/lib/python3/dist-packages'); import pytest; raise SystemExit(pytest.main(['-q','tests/test_registry_live.py','-s']))"
```

Outcome: `1 passed in 31.42s`.

The opt-in gate launched a disposable Registry v3 instance protected by TLS
and bcrypt-backed Basic Auth. It proved that an unauthenticated publication is
rejected and produces no signed statement. It then injected one confirmed
transport outage into the first build/push attempt, exercised the bounded
second attempt, read the pushed manifest digest from the authenticated Registry
API, required equality with BuildKit metadata, and verified the resulting
Ed25519 Capsule supply-chain statement.

Runtime identities:

- Docker client/server: `29.2.1` / `29.2.1`
- Registry: `registry@sha256:1be55279f18a2fe1a74edf2664cac61c1bea305b7b4642dab412e7affdcb3e33`
- BuildKit: `moby/buildkit@sha256:2f5adac4ecd194d9f8c10b7b5d7bceb5186853db1b26e5abd3a657af0b7e26ec`
- htpasswd helper: `httpd@sha256:1b766f17b84026429b7cb243317b142921b24432336e798bc881c43f45ed9567`

Cleanup was verified after the gate: no `omoe-registry-live-*` container,
network, or buildx builder remained. This receipt qualifies the generic release
transport mechanism only; it does not qualify any target model image.
