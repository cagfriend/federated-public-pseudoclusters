import json
import tempfile
import unittest
from pathlib import Path

from .evaluate import scores
from .observations_report import export


class ObservationTests(unittest.TestCase):
    def test_cluster_distribution_includes_empty_clusters(self):
        q = scores([0, 0, 1, 1], [0, 0, 2, 2], 4)
        self.assertEqual(q['cluster_counts'], [2, 0, 2, 0])
        self.assertEqual(q['empty'], 2)
        self.assertEqual(q['cluster_proportions'], [.5, 0., .5, 0.])

    def test_export_writes_tables_and_png_curves(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td); (out / 'runs').mkdir()
            run = dict(case=dict(partition='iid', method='Ours'), setup_seconds=1,
                common_ae_seconds=2, rows=[dict(round=1, seconds=3, timing={'compute_seconds': 2},
                    traffic={'total_bytes': 22,'up_bytes':14,'down_bytes':8},
                    traffic_delta={'total_bytes': 10,'up_bytes':6,'down_bytes':4})],
                setup_traffic={'total_bytes':12,'up_bytes':8,'down_bytes':4},
                setup_details={'feature_extraction_seconds':.2,'common_ae_seconds':2},
                evaluations=[dict(round=0, cumulative_method_seconds=1, cumulative_total_seconds=3,
                    cumulative_bytes=0, clients=[dict(client=0, acc=.5, nmi=.4, ari=.3, occupied=2,
                    empty=0, largest=.5, cluster_counts=[2,2], cluster_proportions=[.5,.5],
                    native_head=dict(acc=.25,nmi=.1,ari=.0,occupied=1,empty=1,largest=1.,cluster_counts=[4,0],cluster_proportions=[1.,0.]))],
                    mean=dict(acc=.5,nmi=.4)), dict(round=1,cumulative_method_seconds=4,
                    cumulative_total_seconds=6,cumulative_bytes=12,clients=[],mean=dict(acc=.5,nmi=.4))])
            (out/'runs'/'iid_Ours.json').write_text(json.dumps(run), encoding='utf-8')
            export(out)
            self.assertTrue((out/'quality.csv').is_file())
            self.assertTrue((out/'round_costs.csv').is_file())
            self.assertTrue((out/'curves.csv').is_file())
            self.assertTrue((out/'curve_iid_acc_round.png').is_file())
            quality = (out/'quality.csv').read_text(encoding='utf-8-sig')
            self.assertIn('native', quality)
            import csv
            with (out/'round_costs.csv').open(encoding='utf-8-sig') as f:
                costs=list(csv.DictReader(f))
            self.assertEqual(costs[0]['cumulative_total_bytes'],'12.0')
            self.assertEqual(costs[1]['delta_up_bytes'],'6.0')
            self.assertEqual(costs[1]['cumulative_up_bytes'],'14.0')
            with (out/'curves.csv').open(encoding='utf-8-sig') as f:
                curves=list(csv.DictReader(f))
            native=[r for r in curves if r['estimator']=='native_mean']
            self.assertEqual(native[0]['acc'],'0.25')
            self.assertEqual({r['estimator'] for r in curves}, {'kmeans','native','kmeans_mean','native_mean'})


if __name__ == '__main__':
    unittest.main()
