import argparse
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
import delivery


class DeliveryTests(unittest.TestCase):
    def fixture(self, folder, missing=False):
        rows=[]
        for r,v in [('1','1'),('2','2'),('3','' if missing else '3'),('mean','' if missing else '2')]:
            rows.append(dict(zip(delivery.FIELDS,['new_dataset','A','new-agent','100','nn_minus_non_nn_pp',r,v,'','','',''])))
        p=folder/'input.csv'
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=delivery.FIELDS);w.writeheader();w.writerows(rows)
        return p

    def args(self, folder, **kw):
        d=dict(csv=self.fixture(folder),ledger=folder/'ledger',study='v-next',source='approved-summary',
               batch='first',kind='formal_test',split='test')
        d.update(kw)
        return argparse.Namespace(**d)

    def test_append_preserves_history_and_separates_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);a=self.args(folder)
            delivery.import_summary(a)
            first=(a.ledger/'first.json').read_bytes()
            a.kind='smoke';a.split='select';a.batch='smoke'
            delivery.import_summary(a)
            a.kind='formal_test';a.split='test'
            s=io.StringIO()
            with redirect_stdout(s):delivery.summarize(a)
            self.assertEqual(len(list(csv.DictReader(io.StringIO(s.getvalue())))),4)
            self.assertEqual((a.ledger/'first.json').read_bytes(),first)
            with self.assertRaises(ValueError):delivery.import_summary(a)
            self.assertEqual((a.ledger/'first.json').read_bytes(),first)

    def test_missing_round_stays_missing(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);a=self.args(folder)
            a.csv=self.fixture(folder,missing=True)
            delivery.import_summary(a)
            rows=delivery.load_ledger(a.ledger)
            self.assertEqual(rows[-1]['value'],'')
            rows[-1]['value']='1.5'
            with self.assertRaises(ValueError):delivery.validate(rows)

    def test_incorrect_mean_and_nonfinite_rejected_before_append(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);a=self.args(folder)
            rows=delivery.read_rows(a.csv)
            for wrong in ('9','nan'):
                rows[-1]['value']=wrong
                with a.csv.open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=delivery.FIELDS);w.writeheader();w.writerows(rows)
                with self.assertRaises(ValueError):delivery.import_summary(a)
                self.assertFalse(a.ledger.exists())

    def test_replay_detects_prediction_mismatch(self):
        import numpy as np
        z=dict(y_true=np.array([0,1]),y_pred=np.array([0,0]),single=np.array([0,0]),
               order=np.array([1,0]),shuffled=np.array([0,0]))
        self.assertEqual(delivery.recount(z)[:2],(1,2))
        z['single']=np.array([0,1])
        with self.assertRaises(ValueError):delivery.recount(z)


if __name__=='__main__':unittest.main()
