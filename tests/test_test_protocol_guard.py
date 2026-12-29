"""Validation-source guard against inherited Test data and ambiguous strict configs."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from test_protocol_guard import enforce_training_protocol, validation_protocol_issue

STRICT = 'configs/example/example_mvtec_strict.py'


class ValidationProtocolGuardTests(unittest.TestCase):
    def test_inherited_test_loader(self):
        test = {'dataset': {'type': 'MVTecADDataset', 'split': 'test'}}
        cfg = {'val_dataloader': test, 'test_dataloader': test}
        self.assertIn("val_dataloader.dataset.split uses split='test'", validation_protocol_issue(cfg, STRICT))

    def test_nested_wrappers_report_exact_test_leaf(self):
        dataset = {'type': 'ConcatDataset', 'datasets': [
            {'type': 'DevelopmentSet'},
            {'type': 'RepeatDataset', 'dataset': {'split': 'test_public'}},
        ]}
        msg = validation_protocol_issue({'val_dataloader': {'dataset': dataset}}, STRICT)
        self.assertIn('datasets[1].dataset.split', msg)
        self.assertIn("split='test_public'", msg)

    def test_explicit_wrapper_split_is_inspected(self):
        cfg = {'val_dataloader': {'dataset': {'type': 'ScopedWrapper', 'split': 'test_private',
                                               'dataset': {'split': 'train'}}}}
        self.assertIn("split='test_private'", validation_protocol_issue(cfg))

    def test_non_test_sources_and_test_mode_are_allowed(self):
        for dataset in [
            {'split': 'train', 'train_val_split_ratio': 0.2, 'train_val_split_subset': 'val'},
            {'type': 'MVTecAD2Dataset', 'split': 'val', 'test_mode': True},
            {'type': 'MVTecLOCODataset', 'split': 'validation'},
            {'type': 'MVTecADDataset'},  # concrete BaoIAD constructor defaults to train
            {'datasets': ({'split': 'train'}, {'dataset': {'split': 'development'}})},
        ]:
            with self.subTest(dataset=dataset):
                cfg = {'val_dataloader': {'dataset': dataset}, 'test_dataloader': {'dataset': {'split': 'test'}}}
                self.assertIsNone(validation_protocol_issue(cfg, STRICT))

    def test_eval_only_or_train_without_validation(self):
        for cfg in [{}, {'val_dataloader': None}, {'val_dataloader': None,
                     'test_dataloader': {'dataset': {'split': 'test'}}}]:
            self.assertIsNone(validation_protocol_issue(cfg, STRICT))

    def test_unknown_strict_loader_is_unresolved(self):
        for cfg in [None, {'val_dataloader': {}}, {'val_dataloader': {'dataset': {'type': 'Unknown'}}},
                    {'val_dataloader': {'dataset': {'datasets': []}}},
                    {'val_dataloader': {'dataset': {'split': '{{_base_.split}}'}}}]:
            with self.subTest(cfg=cfg):
                self.assertIn('Cannot resolve', validation_protocol_issue(cfg, STRICT))
                self.assertIsNone(validation_protocol_issue(cfg, 'configs/foo.py'))
                self.assertIsNone(validation_protocol_issue(cfg, 'configs/mvtec_restricted.py'))

    def test_unrelated_keys_do_not_imply_test(self):
        cfg = {'val_dataloader': {'dataset': {'type': 'IndependentSet', 'split': 'validation',
                'pipeline': [{'split': 'test'}], 'data_root': '/tmp/test-data'}}}
        self.assertIsNone(validation_protocol_issue(cfg, STRICT))

    def test_regad_validates_with_test_loader_even_when_val_loader_disabled(self):
        cfg = {'val_dataloader': None, 'test_dataloader': {'dataset': {'split': 'test'}}}
        self.assertIsNone(enforce_training_protocol(cfg, STRICT, None))
        for protocol in (None, 'independent-fixed-last'):
            with self.subTest(protocol=protocol), self.assertRaisesRegex(ValueError, 'test_dataloader.dataset.split'):
                enforce_training_protocol(cfg, STRICT, protocol, validation_loader_key='test_dataloader')
        output = io.StringIO()
        with redirect_stdout(output):
            enforce_training_protocol(cfg, STRICT, 'author-reference', validation_loader_key='test_dataloader')
        self.assertIn('--protocol author-reference', output.getvalue())
        self.assertIn("test_dataloader.dataset.split uses split='test'", output.getvalue())

    def test_declared_author_reference_labels_unresolved_and_independent_data_truthfully(self):
        for cfg in (None, {'val_dataloader': {'dataset': {'split': 'val'}}}):
            output = io.StringIO()
            with redirect_stdout(output):
                enforce_training_protocol(cfg, STRICT, 'author-reference')
            self.assertIn('Author-reference training', output.getvalue())
            self.assertNotIn("split='test'", output.getvalue())



if __name__ == '__main__':
    unittest.main()
