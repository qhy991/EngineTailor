# Research archive and new evidence

The pre-migration research snapshot is stored separately from the public
working tree under snapshot ID `20261002-c8a3a62` in the owner's research archive.
It contains the complete original source tar, a recoverable Git bundle,
an extracted copy, per-file SHA-256 inventory and the list of records removed
from the public tree. Source commit:
`c8a3a62f2a999985ff7eb1c54710666f1190fad6`.

Experiment runs, campaign state, task contracts, target intake records and
historical measurement boards retain their original bytes there. Previous
plans, receipts and native assets are not qualifications of the renamed source.
Git history is retained for provenance; this cleanup changes the current
checkout, not previously published commits.

New experiments follow the [target lifecycle](TARGET-LIFECYCLE.md): archive
every terminal task under `runs/`, retain campaign decisions and intake hashes,
and promote target source only after independent final qualification.
The archive separation does not waive these requirements. Recipe references
to previous runs resolve in the separately preserved snapshot, while their
current source examples use the canonical namespace.
