"""The image authority cannot be reached through a text or reduced-size contract."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from orchestrate.change_policy import is_whole_file_protected
from orchestrate.task_contract import compile_task_contract, TaskContractError


TASK = '''---
task_contract_version: 2
task_intent: evaluation
change_class: candidate
source_change_paths: enginetailor/models/qwen_image21/engine.py
integration_policy: automated
lifecycle_policy_version: 1
target_id: qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1
model: JoyFusionAI/Qwen-Image-2.1-MLX-4bit
hardware: Apple M4
workload: 512x512 and 1024x576, forty steps
primary_metric: paired_fresh_process_image_latency_ratio_geomean
metric_direction: lower
benchmark_command: "python -m enginetailor.models.qwen_image21.gate --mode=gain"
benchmark_repeats: 3
win_bar: "stable paired positive gain under frozen image protocol"
headroom_citation: measured-profile.json
budget_limit: "120 minutes / 1 candidate"
gate_module: enginetailor.models.qwen_image21.gate
gate_command: "python -m enginetailor.models.qwen_image21.gate --mode=gain"
precision: mlx_affine_q4_mixed_bf16
---
'''


class ImageContractTests(unittest.TestCase):
    def compile(self, text=TASK):
        with tempfile.TemporaryDirectory() as directory:
            task = Path(directory) / 'TASK.md'
            task.write_text(text)
            return compile_task_contract(task, strict=True, repo_root=Path(directory))

    def test_missing_real_evidence_blocks_dispatch(self):
        with self.assertRaisesRegex(TaskContractError, 'image gate admission refused'):
            self.compile()

    @patch('enginetailor.models.qwen_image21.gate.compile_binding', return_value={'test': 'binding'})
    def test_compiler_binds_image_authority_and_intent(self, bind):
        result = self.compile()
        self.assertEqual(result['acceptance']['qwen_image21'], {'test': 'binding'})
        self.assertEqual(result['acceptance']['precision_policy'], 'same_quant')
        self.assertEqual(bind.call_args.kwargs['task_intent'], 'evaluation')
        self.assertEqual(bind.call_args.kwargs['mode'], 'gain')

    def test_target_metric_repeats_and_source_scope_are_fixed(self):
        for old, new in [('dual-v1', 'square-v1'), ('benchmark_repeats: 3', 'benchmark_repeats: 1'),
                         ('metric_direction: lower', 'metric_direction: higher'),
                         ('source_change_paths: enginetailor/models/qwen_image21/engine.py',
                          'source_change_paths: enginetailor/ops/attention.py')]:
            with self.subTest(new=new), self.assertRaises(TaskContractError):
                self.compile(TASK.replace(old, new))

    def test_oracle_and_import_shadow_are_protected_but_engine_is_not(self):
        for path in ['enginetailor/models/qwen_image21/collector.py',
                     'enginetailor/models/qwen_image21/gate.py',
                     'enginetailor/models/qwen_image21/gate_semantic.py', 'mflux/custom.py']:
            self.assertTrue(is_whole_file_protected(path), path)
        self.assertFalse(is_whole_file_protected('enginetailor/models/qwen_image21/engine.py'))
