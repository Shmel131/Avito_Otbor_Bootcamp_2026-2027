"""Fuse two existing Top-10 submissions and validate the result."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from check import read_answer, validate
from dataset import requests
from experiment import comparison


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fuse(left, right, weight, k):
    scores = {}
    for values, w in ((left, 1 - weight), (right, weight)):
        if w == 0:
            continue
        for rank, item in enumerate(values.split(), 1):
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
    return ' '.join(sorted(scores, key=lambda x: (-scores[x], int(x)))[:10])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--old', type=Path, required=True)
    p.add_argument('--boost', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--boost-weight', type=float, default=0.5)
    p.add_argument('--k', type=float, default=5)
    a = p.parse_args()
    if not 0 <= a.boost_weight <= 1 or not a.k > 0:
        p.error('Invalid weights or k')
    # Only publish into a new, empty location. A failed validation cannot replace a prior answer.
    a.out.mkdir(parents=True, exist_ok=False)
    main, _ = requests(a.data)
    left = read_answer(a.old, main)
    right = read_answer(a.boost, main)
    path = a.out / 'answer.csv'
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['request_id', 'item_ids'])
        for key in main['request_id']:
            writer.writerow([key, fuse(left[key], right[key], a.boost_weight, a.k)])
    audit = validate(a.data, a.out, main_only=True)
    record = {'method': 'weighted reciprocal-rank fusion, only top 10',
              'boost_weight': a.boost_weight, 'k': a.k,
              'historical_ndcg': None, 'validation': audit,
              'sha256': sha256(path),
              'old_sha256': sha256(a.old), 'boost_sha256': sha256(a.boost),
              'vs_old': comparison(a.old, path), 'vs_boost': comparison(a.boost, path)}
    (a.out / 'metrics.json').write_text(json.dumps(record, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(record, indent=2, ensure_ascii=False), flush=True)
    print('READY', path.resolve(), flush=True)

if __name__ == '__main__':
    main()
