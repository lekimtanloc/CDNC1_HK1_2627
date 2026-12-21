"""Loader tests only: no evaluation, ranking or metric computation."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('hybrid_labels', ROOT / 'src/evaluation/hybrid_labels.py')
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)


class HybridLabelsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.package = Path(self.tmp.name)
        for name in ['csv_provenance.json', 'supplemental_labels.csv', 'tasks_blinded.csv', 'key_private.csv']:
            shutil.copyfile(ROOT / 'data/annotations/hybrid' / name, self.package / name)

    def edit(self, name, change):
        path = self.package / name
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            columns, rows = reader.fieldnames, list(reader)
        change(rows)
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        manifest_path = self.package / 'csv_provenance.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['files_sha256'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))

    def test_existing_raw_judgments_match_saved_source(self):
        labels, manifest = loader.load_supplemental_labels(self.package)
        saved = json.loads((ROOT / 'results/hybrid/hybrid_evaluation.json').read_text())['pending19']['pairs']
        for annotator, column in [('annotator_01', 'a01'), ('annotator_02', 'a02')]:
            self.assertEqual(labels[annotator], {row['pair_id']: row[column] for row in saved})
        self.assertEqual(manifest['round_id'], 'hybrid_supplemental_reannotation')

    def test_rejects_duplicates_missing_invalid_and_wrong_identity(self):
        mutations = [lambda rows: rows.append(rows[0].copy()), lambda rows: rows.pop(),
                     lambda rows: rows[0].update(a01=''), lambda rows: rows[0].update(a02='3'),
                     lambda rows: rows[0].update(candidate_id='wrong')]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                shutil.copyfile(ROOT / 'data/annotations/hybrid/supplemental_labels.csv', self.package / 'supplemental_labels.csv')
                self.edit('supplemental_labels.csv', mutate)
                with self.assertRaises(ValueError):
                    loader.load_supplemental_labels(self.package)

    def test_u_and_derived_columns(self):
        self.edit('supplemental_labels.csv', lambda rows: rows[0].update(a01='U', merged='999', status='ignored'))
        labels, _ = loader.load_supplemental_labels(self.package)
        pair = next(iter(labels['annotator_01']))
        self.assertIsNone(labels['annotator_01'][pair])

    def test_rejects_tampering(self):
        with (self.package / 'tasks_blinded.csv').open('a') as stream:
            stream.write('tampered')
        with self.assertRaises(ValueError):
            loader.load_supplemental_labels(self.package)


if __name__ == '__main__':
    unittest.main()
