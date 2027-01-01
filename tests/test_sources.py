"""Source package integrity checks. Never imports or executes candidate programs."""
import ast
import csv
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def records(name):
    return json.loads((ROOT / 'provenance' / (name + '.json')).read_text())

class SourcePackageTests(unittest.TestCase):
    def test_formal_cells_and_aliases(self):
        cells = records('formal_cells')
        with (ROOT / 'results/approved_counts.csv').open() as stream:
            counts = list(csv.DictReader(stream))
        identity = lambda x: (x['dataset'], x['label'], int(x['pct']), x['task'], x['status'])
        self.assertEqual(len(cells), 420)
        self.assertEqual(Counter(map(identity, cells)), Counter(map(identity, counts)))
        self.assertEqual(sum(x['status'] == 'final_failure' for x in cells), 6)
        self.assertEqual(len({(x['dataset'], x['task']) for x in cells}), 397)
        self.assertEqual(sum(x['dataset'].startswith('cifar') and x['pct'] == 100 and x['label'].startswith(('rep1/', 'rep2/')) for x in cells), 48)
        self.assertEqual(sum(x['label'].startswith('tuning/') for x in cells), 30)
        by_id = {x['id']: x for x in cells}
        aliases = records('execution_aliases')
        self.assertEqual(sum(len(x['cells']) - 1 for x in aliases), 23)
        for group in aliases:
            for oid in group['cells']:
                self.assertEqual((by_id[oid]['dataset'], by_id[oid]['task']), (group['dataset'], group['task']))

    def test_source_references(self):
        all_records = []
        for name in ('formal_cells', 'selections', 'candidate_attempts', 'tuning_trials', 'archive_sources', 'official_repairs'):
            all_records.extend(records(name))
        self.assertEqual(len({x['id'] for x in all_records}), len(all_records))
        for row in all_records:
            with self.subTest(occurrence=row['id']):
                self.assertEqual(row['state'], 'byte_equal')
                path = Path(row['source'])
                self.assertFalse(path.is_absolute())
                self.assertNotIn('..', path.parts)
                self.assertEqual((ROOT / path).stat().st_size, row['bytes'])
        self.assertEqual(len(records('archive_sources')), 970)
        self.assertEqual(len(records('selections')), 220)
        self.assertEqual(len(records('candidate_attempts')), 1279)
        self.assertEqual(len(records('candidate_slots')), 912)
        attempt_ids = {x['id'] for x in all_records if x['kind'] in ('existing_archive', 'candidate_attempt')}
        for slot in records('candidate_slots'):
            self.assertTrue(set(slot['attempts']) <= attempt_ids)
        repeats = [x for x in records('candidate_slots') if x['family'] == 'cifar_repeat']
        self.assertEqual(len(repeats), 192)
        self.assertEqual(Counter((x['dataset'], x['round']) for x in repeats), Counter({(ds, rep): 48 for ds in ('cifar10', 'cifar100') for rep in (2, 3)}))

    def test_tuning_selection(self):
        groups = defaultdict(list)
        for row in records('tuning_trials'):
            groups[row['dataset'], row['route'], row['round']].append(row)
        self.assertEqual(len(groups), 30)
        selections = {(x['dataset'], x['label']): x for x in records('selections')}
        for (dataset, route, rep), trials in groups.items():
            self.assertEqual(sorted(x['trial'] for x in trials), list(range(8)))
            self.assertEqual(len({json.dumps(x['params']['params'], sort_keys=True) for x in trials}), 8)
            winners = [x for x in trials if x['selected']]
            self.assertEqual(len(winners), 1)
            self.assertEqual(winners[0]['source'], selections[dataset, f'tuning/{route}/{rep}']['source'])
            self.assertTrue(all(x['returncode'] == 0 and x['feedback_available'] for x in trials))

    def test_official_repairs(self):
        cells = {x['id']: x for x in records('formal_cells')}
        repairs = records('official_repairs')
        self.assertEqual({(x['dataset'], x['program']) for x in repairs}, {('cifar10', 'p022'), ('cifar100', 'p018'), ('cifar100', 'p029')})
        self.assertEqual(sum(x['source_changed_after_selection'] for x in cells.values()), 6)
        for repair in repairs:
            self.assertTrue(repair['before_sources'])
            for oid in repair['cells']:
                self.assertEqual(cells[oid]['source'], repair['source'])
                self.assertIn(cells[oid]['selection_source'], repair['before_sources'])
                self.assertTrue(cells[oid]['repair'])

    def test_historical_syntax(self):
        actual = []
        for path in sorted((ROOT / 'programs').rglob('candidate.py')):
            try:
                ast.parse(path.read_bytes(), filename=path.name)
            except SyntaxError as error:
                actual.append((str(path.relative_to(ROOT)), error.lineno, error.msg))
        expected = [(x['source'], x['line'], x['error']) for x in records('syntax_failures')]
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 2)

if __name__ == '__main__':
    unittest.main()
