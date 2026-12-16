import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


scripts = str(Path(__file__).resolve().parents[1] / 'scripts')
with patch.object(sys, 'path', [scripts] + sys.path):
    import run_traffic_experiment as experiment


class StudyTest(unittest.TestCase):
    def test_plan_has_paired_training_and_separate_first_seed_controls(self):
        with patch.object(sys, 'argv', ['run_traffic_experiment.py', 'study', '--cpu']), \
                patch.object(experiment, 'use_workspace_dependencies'), \
                patch.object(experiment, 'train_one') as train, redirect_stdout(io.StringIO()):
            experiment.main()
        plan = [call.args[3:] for call in train.call_args_list]
        main = {(seed, 'X', 30, mode) for seed in (12345, 12346, 12347)
                for mode in ('fifo', 'strict', 'fixed', 'adaptive', 'fedavg')}
        extra = {(12345, 'X', 30, policy) for policy in
                 ('fixed05', 'adaptive_1_3', 'adaptive_3_10', 'adaptive_5_15')}
        extra.add((12345, 'D', 100, 'adaptive'))
        self.assertEqual(len(plan), 20)
        self.assertEqual(set(plan), main | extra)
        for call in train.call_args_list:
            self.assertEqual(call.args[1:3], (50, 'data/traffic_femnist'))
        fixed = experiment.scheduler_settings('fixed05')
        self.assertEqual((fixed['policy'], fixed['rho']), ('fixed', .05))

    def test_trace_verification_rejects_early_aggregation_or_unapplied_updates(self):
        rows, updates = [], []
        for rnd in range(9):
            now = 10 * rnd
            spec = [2, 3, 4] if rnd == 8 else []
            rows.append(dict(round=rnd, normal_required=1, normal_clients=[1],
                             spec_required=3 if spec else None, applied_spec_clients=spec,
                             normal_ready_s=now + 1, spec_ready_s=now + 4 if spec else None,
                             aggregate_s=now + (4 if spec else 1)))
            for client in [1] + spec:
                updates.append(dict(payload_id=len(updates), client=client, version=rnd,
                                    kind='normal' if client == 1 else 'spec',
                                    received_s=now + client))
        report = dict(policy='adaptive', initial_rho=.30, low_s=.1, high_s=.3,
                      completed_rounds=9, final_test_acc=.4, tta_status='not_reached',
                      updates=updates, rounds=rows, spec_active={'rounds': [8]},
                      bytes=dict(download=12, access=12, normal=9, spec=3),
                      spec_jobs_executed=3, spec_unique_updates_applied=3)
        experiment.verify(report, 9, 'adaptive', normal_quota=1)
        for key, change in [('aggregate_s', 81), ('spec_ready_s', 81),
                            ('applied_spec_clients', [2, 3, 5])]:
            with self.subTest(key=key), patch.dict(rows[-1], {key: change}):
                with self.assertRaises(RuntimeError):
                    experiment.verify(report, 9, 'adaptive', normal_quota=1)


if __name__ == '__main__':
    unittest.main()
