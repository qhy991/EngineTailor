"""One package per supported `(model, hardware, workload)` lane.

A lane owns its model definition, loader, gate, benchmarks and plans. The
substrate it sits on -- `omoe.ops`, `omoe.backends`, `omoe.runtime`,
`omoe.harness` -- never imports a lane; the arrow only points inward.
"""
