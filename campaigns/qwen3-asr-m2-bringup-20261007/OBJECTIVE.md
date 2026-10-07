# Qwen3-ASR-1.7B Apple M2 controlled bring-up

The user requested ModelScope Qwen3-ASR download followed by twelve hours of
EngineTailor optimization on this local Metal machine, using gpt-6.1-sol xhigh
and SGLang-Omni as an external comparison. This preparation lane qualifies a
new target before the separate twelve-hour optimization campaign starts.

Target: Qwen/Qwen3-ASR-1.7B official ModelScope original checkpoint; Apple M2,
17179869184 bytes unified memory, one Metal GPU. Pin downloaded file revisions
and official SHA256 values. Workload: real Chinese and English speech,
batch one, offline complete transcription, greedy generation, no timestamps.
Freeze audio assets and all preprocessing/prompt/stopping rules before trials.

The parent orchestrator owns controlled bootstrap on campaign/* and trusted
judge review. No optimization worker or persistent manager starts in this
preparation lane. Establish an upstream reference and unmodified Metal path,
complete outputs, teacher-forced numerical gate, corrupt negative control,
semantic collector, stock latency/profile and source-bound bootstrap evidence.
Never change an existing oracle or claim an unmeasured speedup. Runtime source
stays in the campaign branch until final independent target qualification.

The planned optimization lane uses gpt-6.1-sol xhigh for manager and workers,
one worker at a time, the existing global Metal measurement lock, exactly
12 hours from its campaign creation, with the final hour reserved for
qualification/evidence. Preparation is not an optimization result. Preserve
prior experiments and all downloaded assets. Do not push remote refs.
