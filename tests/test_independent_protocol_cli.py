"""Protocol routing must precede any dataset access, Runner or result selection."""
import sys
from unittest import TestCase
from unittest.mock import patch

from tools import benchmark, train


class ProtocolCLI(TestCase):
    def test_train_routes_independent_before_loading_reference_config(self):
        argv = ['train.py', 'custom.py', '--protocol', 'independent-fixed-last', '--work-dir', 'new',
                '--categories', 'bottle', '--data-root', 'data', '--offline']
        with patch.object(sys, 'argv', argv), patch('baoiad.independent_training.train_fixed_last') as run:
            with patch.object(train.Config, 'fromfile', side_effect=AssertionError('unexpected reference config')):
                train.main()
        run.assert_called_once_with('custom.py', 'data', ['bottle'], 'new', offline=True)

    def test_benchmark_independent_runs_separate_train_only_categories(self):
        argv = ['benchmark.py','--protocol','independent-fixed-last','--methods','rd',
                '--categories','bottle','grid','--data_root','data','--work-dir-root','new']
        with patch.object(sys,'argv',argv), patch('baoiad.independent_training.train_fixed_last') as run:
            with patch.object(benchmark,'run_method',side_effect=AssertionError('legacy benchmark selected')):
                benchmark.main()
        self.assertEqual([(c.args[2],c.args[3]) for c in run.call_args_list],
                         [(['bottle'],'new/rd/bottle'),(['grid'],'new/rd/grid')])

    def test_benchmark_rejects_test_validation_before_child(self):
        cfg='configs/rd/rd_wrn50_256_mvtec_strict.py'
        with patch.object(benchmark.subprocess,'Popen',side_effect=AssertionError('unexpected child')):
            with self.assertRaisesRegex(ValueError,'split=.*test'):
                benchmark.run_method(cfg,'data','bottle','cpu',None,None,'unused',5)

    def test_test_alias_requires_reference_protocol_before_build(self):
        cfg='configs/rd/rd_wrn50_256_mvtec_strict.py'
        base=['train.py',cfg,'--cpu','--offline']
        with patch.object(sys,'argv',base), patch.object(train.Runner,'from_cfg') as runner:
            with self.assertRaisesRegex(ValueError,'split=.*test'):
                train.main()
            runner.assert_not_called()
        with patch.object(sys,'argv',base+['--protocol','author-reference']), patch.object(train.Runner,'from_cfg') as runner:
            train.main()
            runner.return_value.train.assert_called_once()
