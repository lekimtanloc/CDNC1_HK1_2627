"""Validate raw judgments from the supplemental Hybrid annotation round."""
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path, required):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: missing columns')
        rows = list(reader)
    ids = [row['pair_id'] for row in rows]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError(f'{path}: empty or duplicate pair_id')
    return {row['pair_id']: row for row in rows}


def load_supplemental_labels(package):
    package = Path(package)
    manifest = json.loads((package / 'csv_provenance.json').read_text())
    if manifest['round_id'] != 'hybrid_supplemental_reannotation':
        raise ValueError('Unexpected annotation round')
    for name, expected in manifest['files_sha256'].items():
        if Path(name).name != name or digest(package / name) != expected:
            raise ValueError(f'Annotation input hash mismatch: {name}')
    tasks = read_rows(package / 'tasks_blinded.csv', {'pair_id'})
    key = read_rows(package / 'key_private.csv', {'pair_id', 'query_id', 'candidate_id'})
    labels = read_rows(package / 'supplemental_labels.csv', {'pair_id', 'query_id', 'candidate_id', 'a01', 'a02'})
    if set(tasks) != set(key) or set(tasks) != set(labels) or len(tasks) != 19:
        raise ValueError('Supplemental task/key/label sets must contain the same 19 pairs')
    identities = [(row['query_id'], row['candidate_id']) for row in key.values()]
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate query/candidate in annotation key')
    result = {'annotator_01': {}, 'annotator_02': {}}
    for annotator, column in [('annotator_01', 'a01'), ('annotator_02', 'a02')]:
        if manifest['annotators'][annotator]['csv_column'] != column:
            raise ValueError('Annotator/column mismatch')
        for pair_id, row in labels.items():
            if (row['query_id'], row['candidate_id']) != (key[pair_id]['query_id'], key[pair_id]['candidate_id']):
                raise ValueError(f'Pair identity mismatch: {pair_id}')
            raw = row[column].strip()
            if raw not in {'0', '1', '2', 'U'}:
                raise ValueError(f'Missing or invalid judgment: {pair_id}/{annotator}')
            result[annotator][pair_id] = None if raw == 'U' else int(raw)
    return result, manifest
