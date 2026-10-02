# ENGINETAILOR Capsule Catalog operations

The Capsule Catalog is shared platform infrastructure. It is deployed once per
control-plane authority; target agents publish immutable Capsule records to it
and never generate their own Catalog service.

## Start one durable authority

Create a dedicated storage directory and an owner-only bearer-token file. The
token must be one UTF-8 line of at least 32 characters and its POSIX mode must
be `0600` or stricter. Secrets are intentionally not accepted through command
line values or environment variables.

```bash
install -d -m 0700 /var/lib/enginetailor/catalog /run/secrets
umask 077
printf '%s' '<at-least-32-random-characters>' \
  > /run/secrets/enginetailor-catalog-token

python -m enginetailor.artifacts.catalog_server \
  --storage-root /var/lib/enginetailor/catalog \
  --bearer-token-file /run/secrets/enginetailor-catalog-token \
  --host 0.0.0.0 --port 8081 \
  --tls-certificate /run/secrets/catalog.crt \
  --tls-private-key /run/secrets/catalog.key
```

Loopback is the safe default. A non-loopback listener requires TLS unless the
operator supplies the explicit `--allow-insecure-public` escape hatch. Uvicorn
proxy-header trust is disabled, response server/date headers are disabled, and
one server process is used. Multiple local processes may independently open
the same storage root because commits are protected with `flock`; deployment
on a network filesystem requires separately proving its lock, rename, and
`fsync` semantics.

## Wire surface

- `GET /live`: process liveness; no credentials and no storage read.
- `GET /ready`: storage readability and recovery readiness; no credentials.
- `GET /health`: authenticated compatibility readiness endpoint.
- `GET /v1/catalog/current`: canonical current snapshot with `ETag`.
- `GET /v1/catalog/revisions/<n>`: immutable historical snapshot.
- `PUT /v1/catalog/current`: canonical snapshot commit with mandatory
  `If-Match: "<revision>"` compare-and-swap.

Snapshot reads and writes require Bearer authentication. Request and response
bodies are bounded, noncanonical JSON is rejected, stale writers receive 412,
and storage details are not disclosed over HTTP.

## Durable alias retirement

Service retirement is control-plane intent, not a target-Agent output. The
joined workflow is `CatalogDeploymentController.retire(alias,
expected_catalog_revision=...)`: it first commits
`CatalogTransaction.unbind(alias)` through compare-and-swap, then deactivates
the Runtime route. A stale revision or unknown alias therefore changes no
Runtime state. The resulting immutable Catalog revision retains the Capsule
entries and removes only the route, so a restarted controller cannot lazily
resurrect the retired alias. The Runtime step drains only residents no other
active alias uses. If drain fails, `DeploymentRetirementError` still carries
the committed retirement revision and pending reclamation outcome; inspect
`deployment_status()` and call `retry_reclamation()`. Do not rebind the alias
to a possibly draining resident.

Low-level operators may issue the same two steps separately, but must preserve
that order: durable CAS unbind first, Runtime deactivation second.

Rollback is equally explicit: restore the older Catalog revision first, then
call `activate`/`reconcile`. Catalog CAS failure means runtime deactivation must
not begin. Conversely, once unbind commits, its durable intent remains retired
even if Host reclamation needs retry.

Do not use retirement for an ordinary process restart. Coordinated
`CatalogDeploymentController.shutdown()` leaves Catalog routes unchanged,
stops all in-process routing, gracefully unloads every controller-verified
resident (including warm residents from a partial preload), and closes the
Runtime Host only after reclamation succeeds. Restart the Controller and Host
as one ownership unit, then reconcile the still-durable Catalog intent. The
controller deliberately does not guess the DeploymentPolicy of resident state
left by another controller process.

For a Catalog commit that changes multiple aliases, use
`reconcile_revision(policies)` rather than a loop of per-alias reconcile calls.
The policy mapping must cover exactly every route in the pinned snapshot. The
controller resolves and loads the complete revision first; any failure leaves
all existing routing views unchanged. Only after every alias is resident does
it atomically publish the full routing map, deactivate aliases removed by the
revision, and reclaim stale or partially preloaded residents using each
resident's bound policy. This preserves the Catalog transaction boundary in
the service control plane.

## Deployment supervision

`CatalogDeploymentSupervisor.step()` is the deterministic operator-owned
observation/apply boundary. Each step reads one immutable Catalog snapshot,
resolves an exact policy for every alias, and either proves the Controller is
already converged or calls `reconcile_revision` with the observed revision as
an optimistic-concurrency precondition. The Controller checks that revision
both before preload and again immediately before routing publication. If the
Catalog advances while policy resolution, artifact verification, or Host load
is in flight, the step raises `CatalogConflictError` and publishes no stale
route. A verified warm resident may remain controller-owned; the next step
reuses or reclaims it while converging to the latest revision.

Production policy resolution may use the versioned
`DeploymentPolicyAuthority` rather than an in-process map. Every canonical
policy snapshot has its own monotonic revision, is bound to one exact Catalog
revision, and covers exactly the aliases in that Catalog snapshot. Local
storage provides process locking, contiguous immutable history, atomic CAS,
restart recovery, and rollback. The authenticated HTTPS/ASGI wire exposes
current and historical reads plus `If-Match` writes. The Supervisor records
observed and applied policy revisions independently and invokes a revision
guard at the final pre-publication point. A racing policy commit therefore
cannot cut over stale policy even if artifact resolution already loaded a warm
resident. Retry explicitly rebinds under the newest policy. With a
`GenerationRuntimeHost`, same-Capsule policy replacement loads the new
generation without changing the current route, atomically publishes the new
bindings, and only then drains the old generation with its old policy timeout.
Preload failure preserves the old route; old-generation drain failure preserves
the new route and remains independently retryable. Shared aliases must still
use one exact policy and reuse one prepared generation. Rollback never adopts
a pending/draining generation: after cleanup it loads that policy generation
fresh. Hosts without this extension retain the safe deactivate/drain/reload
fallback. Binding, active-deployment, pending-reclamation, and typed
reclamation outcome contracts expose the generation while legacy Capsule-id
summaries remain available.

Request serving uses the separate `DeploymentRequestGateway`. Its hot path can
only call `route_active`, so an HTTP/RPC adapter cannot lazily load a Capsule,
publish Catalog state, or inject DeploymentPolicy. Stable/canary selection is
resolved once, the request is pinned to that exact binding through streaming
and cancellation, and only the routing-key hash survives. A later rollout
routes new requests to the new binding while existing requests drain on their
original EngineInstance.

The optional OpenAI-compatible adapter is a separate host process surface over
that gateway. `model`/`x-enginetailor-alias` selects only an operator-configured alias;
authentication, scope, tenant, rate, and concurrency admission completes
before the tenant id becomes the canary routing key. Both non-streaming and SSE
requests use the same normalized `GenerationRequest`; a real ASGI disconnect
cancels the pinned binding and releases the tenant permit. Protocol fields,
credentials, prompts, tenants, and raw routing keys never enter Catalog,
DeploymentPolicy, Capsule descriptors, or gateway metrics.

The policy authority has a standalone production entrypoint at
`python -m enginetailor.control_plane.policy_server`. It shares the Catalog/release
server hardening contract: owner-only token file, loopback-safe defaults,
TLS/private-key validation, one worker, hidden proxy/server/date headers, and
startup validation of the process-locked immutable revision history.

The production deployment `/metrics` surface joins three collision-free views:
Supervisor/Service convergence revisions, Controller resident state
(`active`, `staged`, or `retired`) and reclamation failures, and Runtime Host
health. Every resident series carries the exact Capsule and deployment
generation. Reclamation labels contain only the sanitized exception type, not
exception text or target/request data, so a failed retired-generation drain can
alert without making the replacement route look unhealthy.
The Supervisor does not hold its state lock across reconcile or drain, so this
surface remains readable while a retired generation is blocked in reclamation.
The old and replacement generation retain independently observable readiness.

A no-op requires more than equal revision numbers: lifecycle must be open,
active routes, bound policies, and resident Capsule identities must exactly
match the snapshot, and no reclamation may be pending. The sanitized
supervisor state separates `observed_revision` from `applied_revision` and
stores only an exception type, never exception text, credentials, or target
output. `step()` deliberately contains no sleep, daemon thread, or retry
policy. `CatalogDeploymentService` layers an interruptible polling loop and
bounded jittered exponential backoff over that primitive. Its read-only ASGI
surface publishes sanitized `/live`, `/ready`, `/health`, and Prometheus
`/metrics`; readiness requires an open Controller and exact supervisor
convergence, and any failed observation immediately clears it. Stop first
wakes the loop and clears readiness, then coordinates route stop, resident
drain/unload, and Host close. An incomplete close remains `stopping` and may be
retried without repeating a successful unload.

No mutable deployment checkpoint is trusted on restart. A fresh
Service+Supervisor+Controller+Host ownership unit rereads current Catalog
intent, re-resolves and verifies the signed artifacts, and reconstructs the
resident set before becoming ready. The operator assembly still owns policy
configuration, Catalog credentials, signed-artifact roots, OS signal wiring,
the ASGI network runner, alert routing, and process restart policy; none of
those values enter target Capsules.

The process wiring input is a canonical deployment bootstrap manifest. V1
contains static exact alias policies; v2 replaces them with a remote versioned
policy authority and a third owner-only credential-file path. The modes are
mutually exclusive. Both schemas contain only remote authority
URLs, absolute credential-file and public-key paths, OCI cache/transport
paths, explicit Capsule-to-model roots, service retry policy, and
health-listener policy. Inline bearer tokens, inline key material,
unknown fields, noncanonical JSON, duplicate identities, implicit aliases,
relative paths, insecure remote authorities, and accidental public health
listeners fail closed. The manifest is configuration, not an applied-state
checkpoint and not a target-Agent artifact.

Run the assembled ownership unit only from that manifest:

```bash
python -m orchestrate.deployment_bootstrap \
  --manifest /etc/enginetailor/deployment.json \
  --log-level info
```

Startup admits every configured owner-only bearer-token file, every public trust root, the
canonical owner-only OCI environment file, all model roots, and any health TLS
material before the first Catalog network read. Assembly creates a
signed-Capsule-only Host but does not contact the release index, pull OCI
content, discover a Provider, or invoke an engine factory. Those operations
begin only when the supervisor observes a routed Catalog entry, in the order
release verification, digest-pinned materialization, independent Host
re-verification, then engine creation. A startup failure after Host creation
closes it. The main thread owns `SIGINT`/`SIGTERM`; either signal or health
server failure stops readiness and polling, drains/unloads residents, closes
the Host, stops the hardened single-worker server, and restores the previous
signal handlers.

The explicit live loopback lane starts real authenticated durable Catalog,
release-index, and DeploymentPolicy authorities plus deployment health. Under
bootstrap v2 it deploys a test-signed Capsule at policy revision 1, commits
revision 2, and proves the new generation routes while the old generation is
still blocked in drain. It then observes applied-policy metrics, terminates by
`SIGTERM`, and constructs a second fresh ownership unit from the same
authorities and verified cache. Both generations and all server threads close;
the second start reconstructs revision 2 and re-verifies the cache without
another materialization. This lane isolates authority/restart/signal
integration with a local test copier; the Registry join remains separate.

The opt-in Registry lane closes that remaining join with an authenticated TLS
Registry 3 and isolated BuildKit builder. The published test-signed Capsule is
resolved through bootstrap v2 and Docker transport into the signed-only Host.
The first unit advances policy revision 1 to 2 and generation-cutovers using
the already verified cache with no additional Docker command. A second fresh
unit calls both authorities again and re-verifies the same cache, again without
Docker inspect or extraction. All engines close, and the gate proves the
builder, Registry container, and isolated network are absent after cleanup.
Test-only signing still makes this mechanism evidence rather than an owner
release.

## Crash and fault behavior

A commit writes and `fsync`s the next immutable revision before atomically
updating `current.json`. On restart, exactly one canonical contiguous revision
ahead of `current.json` is treated as an interrupted pointer update and rolled
forward. Missing history, a jump, multiple future revisions, noncanonical
bytes, or identity mismatch fail closed.

The HTTPS client does not retry ambiguous CAS writes. Transport timeouts,
disconnects, malformed `(status, body)` results, oversized responses, invalid
status codes, and noncanonical snapshots become `CapsuleContractError` rather
than leaking connector-specific exceptions. Callers may retry a read; after an
ambiguous write they must read the current revision before deciding what to do.

The production gate is covered by `tests/test_capsule_catalog.py`,
`tests/test_catalog_http_service.py`, and `tests/test_catalog_server.py`.
It includes independent-process CAS serialization, revision-written/pointer-
not-written recovery, readiness degradation, HTTP transport/size/schema
faults, secret permissions, public-bind TLS enforcement, and hardened runner
arguments. A live deployment must additionally qualify its actual process
manager, TLS material, filesystem semantics, and network path.
The optional Uvicorn lane also performs a real loopback TCP commit, stops the
server, reopens the same durable root in a new server, and verifies that the
committed revision remains current.
