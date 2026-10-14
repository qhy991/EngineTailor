# KerSor launcher false positive repaired

The shell validator scanned every argument for an option containing `c`.
Consequently `bash manager_start.sh campaign --replace` was treated as a
missing Bash `-c` payload, although `--replace` belongs to the script.

The generic parser now stops shell-option interpretation at the script operand
or `--`. It preserves option-value handling for `-o`, `-O`, `--rcfile` and
`--init-file`, and continues checking protected hook targets. No launcher
whitelist, hook disabling or acceptance-policy relaxation was introduced.
Local source commit:43270cef. Concurrent launcher-regression additions were
retained and the resulting source/plugin suites were rerun:329 tests passed.

Updated both the canonical KerSor scripts/validate-hook-command.py and the
installed personal/kersor/3.5.0+codex.20260906052411 copy. Each has regression
coverage and English/Chinese Unreleased changelog entries. The two hook-command
suites pass320 tests combined, including real hooks and shell command payloads.
The canonical impacted-test driver selected its full suite; see
/tmp/clef-kersor-impacted-tests.log for that separate run.

The previously rejected manager_start.sh --replace invocation succeeded.
The manager has a fresh active tracked Goal and actually executed source reads;
the campaign loop and deterministic supervisor are running. Local weights only,
HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1. Original deadline and counters remain.
This repairs execution readiness; no CLEF quality/performance result is implied.
