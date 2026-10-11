import time
import unittest
from pathlib import Path
from unittest.mock import patch
from orchestrate.hmz_image_service import process_request


class ImageServiceTests(unittest.TestCase):
    def call(self, request, **changes):
        arguments = dict(workspace=Path('/unused'), config=Path('/unused.json'), digest='a'*64,
                         control=Path('/unused'), deadline=time.time()+100, cutoff=time.time()+50)
        arguments.update(changes)
        return process_request(request, **arguments)

    def test_no_arbitrary_command_or_path(self):
        for request in ({'id':'a','action':'shell'}, {'id':'../escape','action':'final'},
                        {'id':'a','action':'screen','command':['true']}):
            with self.subTest(request=request), patch('subprocess.Popen') as process:
                with self.assertRaises(ValueError):
                    self.call(request)
                process.assert_not_called()

    def test_source_cutoff_blocks_new_checkpoint_and_screen(self):
        for action in ('checkpoint','screen','submit'):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError,'cutoff'):
                self.call({'id':'a','action':action}, cutoff=time.time()-1)

    def test_hard_cutoff_blocks_final(self):
        with self.assertRaisesRegex(ValueError,'cutoff'):
            self.call({'id':'a','action':'final'}, deadline=time.time()-1)

    def test_arbitrary_revision_rejected(self):
        with self.assertRaisesRegex(ValueError,'Exact committed'):
            self.call({'id':'a','action':'screen','candidate':'HEAD; false'})


if __name__ == '__main__':
    unittest.main()
