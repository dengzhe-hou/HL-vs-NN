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

    def row(self, metric, value, model='gpt-6-astra', round='1', **kw):
        r=dict(zip(delivery.FIELDS, ['new_dataset','A',model,'100',metric,round,value,'','','','']))
        r.update(kw)
        return r

    def append_rows(self, a, rows, batch):
        a.batch=batch
        with a.csv.open('w', newline='') as f:
            w=csv.DictWriter(f, fieldnames=delivery.FIELDS)
            w.writeheader();w.writerows(rows)
        delivery.import_summary(a)

    def test_signed_differences_across_batches_in_every_order(self):
        import itertools
        cases=[
            [self.row('nn_pct','90'), self.row('non_nn_pct','80'),
             self.row('nn_minus_non_nn_pp','10')],
            [self.row('nn_minus_non_nn_pp','10'),
             self.row('nn_minus_non_nn_pp','3',model='gpt-6.3-astra'),
             self.row('change_pp','-7',model='6.3-6')]]
        for good in cases:
            for order in itertools.permutations(range(3)):
                for wrong in (False, True):
                    with self.subTest(metric=good[-1]['metric'],order=order,wrong=wrong):
                        with tempfile.TemporaryDirectory() as d:
                            a=self.args(Path(d)); snapshots={}
                            rows=[dict(r) for r in good]
                            if wrong: rows[-1]['value']=str(-float(rows[-1]['value']))
                            for i,j in enumerate(order):
                                if i==2 and wrong:
                                    with self.assertRaisesRegex(ValueError,'Signed difference'):
                                        self.append_rows(a,[rows[j]],str(i))
                                    self.assertFalse((a.ledger/(str(i)+'.json')).exists())
                                else:
                                    self.append_rows(a,[rows[j]],str(i))
                                    snapshots[str(i)]=(a.ledger/(str(i)+'.json')).read_bytes()
                            for name, content in snapshots.items():
                                self.assertEqual((a.ledger/(name+'.json')).read_bytes(),content)

    def test_negative_zero_rounded_and_missing_differences(self):
        cases=[('79.99','90.00','-10.01'), ('80','80','0'),
               ('90.00','80.00','10.01'), ('90.004','80.001','10.003'),
               ('','80',''), ('90','',''), ('','','')]
        for a,b,gap in cases:
            with self.subTest(values=(a,b,gap)), tempfile.TemporaryDirectory() as d:
                args=self.args(Path(d))
                self.append_rows(args,[self.row('nn_pct',a),self.row('non_nn_pct',b),
                                       self.row('nn_minus_non_nn_pp',gap)],'values')
                self.assertEqual(delivery.load_ledger(args.ledger)[-1]['value'],gap)
        for a,b,gap in [('90','80','-10'), ('90.004','80.001','10.01'),
                        ('','80','0'), ('90','','10'), ('90','80','')]:
            with self.subTest(invalid=(a,b,gap)), tempfile.TemporaryDirectory() as d:
                args=self.args(Path(d))
                with self.assertRaises(ValueError):
                    self.append_rows(args,[self.row('nn_pct',a),self.row('non_nn_pct',b),
                                           self.row('nn_minus_non_nn_pp',gap)],'bad')
                self.assertFalse(args.ledger.exists())

    def test_endpoint_rounding_zero_and_missing_in_one_batch(self):
        for old,new,change in [('10.00','3.00','-7.01'), ('-5','-5','0'),
                               ('-5','-8','-3'), ('','3','')]:
            with self.subTest(values=(old,new,change)), tempfile.TemporaryDirectory() as d:
                a=self.args(Path(d))
                rows=[self.row('change_pp',change,model='6.3-6'),
                      self.row('nn_minus_non_nn_pp',new,model='gpt-6.3-astra'),
                      self.row('nn_minus_non_nn_pp',old)]
                self.append_rows(a,rows,'endpoint')
                self.assertEqual(delivery.load_ledger(a.ledger)[0]['value'],change)
        with tempfile.TemporaryDirectory() as d:
            a=self.args(Path(d))
            with self.assertRaises(ValueError):
                self.append_rows(a,[self.row('change_pp','0',model='6.3-6'),
                                    self.row('nn_minus_non_nn_pp',''),
                                    self.row('nn_minus_non_nn_pp','3',model='gpt-6.3-astra')],'bad')
            self.assertFalse(a.ledger.exists())

    def test_rounded_mean_and_partial_endpoint_scope(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(Path(d))
            rows=[self.row('nn_minus_non_nn_pp',v,round=r)
                  for r,v in [('3','-1.00'),('1','-1.01'),('2','-1.01'),('mean','-1.01')]]
            self.append_rows(a,rows,'rounded')
            # Unknown endpoint identifiers have no endpoint mapping in this schema.
            self.append_rows(a,[self.row('change_pp','-3',model='future-pair')],'unmapped')
            # An explicit missing endpoint propagates to the mapped change.
            self.append_rows(a,[self.row('nn_minus_non_nn_pp','',model='gpt-6.3-astra'),
                                self.row('change_pp','',model='6.3-6')],'missing')
            # A different study cannot supply an operand for this study.
            a.study='other'
            self.append_rows(a,[self.row('nn_pct','90'),self.row('non_nn_pct','80')],'other')

    def test_replay_detects_prediction_mismatch(self):
        import numpy as np
        z=dict(y_true=np.array([0,1]),y_pred=np.array([0,0]),single=np.array([0,0]),
               order=np.array([1,0]),shuffled=np.array([0,0]))
        self.assertEqual(delivery.recount(z)[:2],(1,2))
        z['single']=np.array([0,1])
        with self.assertRaises(ValueError):delivery.recount(z)


if __name__=='__main__':unittest.main()
