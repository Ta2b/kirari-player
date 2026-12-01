"""Host-only checks; no TRT, CUDA or player process is launched."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import tuner


class Operational(unittest.TestCase):
    def test_root_budget_includes_packed_and_campaign(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/'input-temp').mkdir(); (root/'campaigns').mkdir()
            (root/'input-temp/packed').write_bytes(b'x'*60)
            (root/'campaigns/engine').write_bytes(b'x'*39)
            with patch.object(tuner,'LIMIT',100):
                self.assertEqual(tuner.budget(root),99)
                (root/'campaigns/log').write_bytes(b'x'*2)
                with self.assertRaises(tuner.ArtifactBudgetExceeded): tuner.budget(root)

    def test_exited_leader_is_not_drained_group(self):
        child=Mock(pid=1234); child.poll.return_value=0
        with patch.object(tuner,'wait_group_gone',side_effect=[False,False,True]), \
             patch.object(tuner.os,'killpg') as kill:
            tuner.terminate_group(child)
        self.assertEqual(kill.call_args_list,[call(1234,signal.SIGTERM),call(1234,signal.SIGKILL)])

    def test_surviving_group_is_fatal(self):
        child=Mock(pid=1234); child.poll.return_value=0
        with patch.object(tuner,'wait_group_gone',return_value=False),patch.object(tuner.os,'killpg'):
            with self.assertRaises(tuner.ProcessGroupCleanupError): tuner.terminate_group(child)

    def test_periodic_budget_overflow_drains_group(self):
        child=Mock(pid=1234)
        child.wait.side_effect=subprocess.TimeoutExpired(['fake'],.5)
        with patch.object(tuner.subprocess,'Popen',return_value=child), \
             patch.object(tuner,'budget',side_effect=[0,tuner.ArtifactBudgetExceeded('too big')]), \
             patch.object(tuner,'terminate_group') as clean:
            with self.assertRaises(tuner.ArtifactBudgetExceeded):
                tuner.run_group(['fake'],Path('/tmp'),{},None,3,Path('/tmp'))
        clean.assert_called_once_with(child)

    def test_normal_leader_exit_with_live_group_aborts(self):
        child=Mock(pid=1234); child.wait.return_value=0
        with patch.object(tuner.subprocess,'Popen',return_value=child),patch.object(tuner,'budget'), \
             patch.object(tuner,'group_exists',return_value=True),patch.object(tuner,'terminate_group') as clean:
            with self.assertRaises(tuner.ProcessGroupCleanupError):
                tuner.run_group(['fake'],Path('/tmp'),{},None,3,Path('/tmp'))
        clean.assert_called_once_with(child)

    def test_proof_failure_overrides_recoverable_timeout(self):
        child=Mock(pid=1234)
        with patch.object(tuner.subprocess,'Popen',return_value=child),patch.object(tuner,'budget'), \
             patch.object(tuner,'terminate_group',side_effect=OSError('not proven')):
            with self.assertRaises(tuner.ProcessGroupCleanupError):
                tuner.run_group(['fake'],Path('/tmp'),{},None,0,Path('/tmp'))

    def test_real_local_group_exit_and_timeout(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with (root/'log').open('w') as log:
                self.assertEqual(tuner.run_group([sys.executable,'-c','pass'],root,os.environ.copy(),log,3,root),0)
                with self.assertRaises(subprocess.TimeoutExpired):
                    tuner.run_group([sys.executable,'-c','import time; time.sleep(10)'],root,
                                    os.environ.copy(),log,.1,root)


if __name__=='__main__': unittest.main()
