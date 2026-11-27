"""Export the archived GitHub metrics and compare overlapping MNIST runs."""

import csv
from hashlib import sha1
from statistics import mean

import numpy as np

from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_external_comparison.run import save_csv
from experiments.relation_research.validated_distill import save_comparison_reports


PARTITION = 'dirichlet_0.1'
BUDGET = 120_000_000


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def git_blob(path):
    data = path.read_bytes()
    return sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


class HistoricalComparison:
    def __init__(self, directory):
        provenance_path = directory / 'provenance.json'
        metadata = read(provenance_path)
        self.fingerprints = metadata['runs']
        self.manifest = dict(source=metadata['source'], provenance_sha256=sha(provenance_path),
                             seeds=sorted(map(int, self.fingerprints)))
        for name in ('curves', 'budget_comparison'):
            path = directory / f'{name}.csv'
            key = 'curve_git_blob' if name == 'curves' else 'budget_git_blob'
            if git_blob(path) != metadata[key]:
                raise ValueError(f'GitHub archive checksum mismatch: {path}')
            self.manifest[key] = metadata[key]

        def is_matched(row):
            return row['partition'] == PARTITION and row['seed'] in self.fingerprints

        self.curves = {(int(r['seed']), r['arm'], int(r['round'])): r
                       for r in read_csv(directory / 'curves.csv') if is_matched(r)}
        self.budget = {(int(r['seed']), r['arm']): r
                       for r in read_csv(directory / 'budget_comparison.csv') if is_matched(r)}

    def verify_run(self, run):
        seed = str(run['case']['seed'])
        if seed not in self.fingerprints:
            return
        expected = self.fingerprints[seed]
        if run['initial'] != expected['initial']:
            raise ValueError(f'Seed {seed} initial model differs from the GitHub baseline')
        if [r['schedule'] for r in run['rows']] != expected['schedule']:
            raise ValueError(f'Seed {seed} public edge schedule differs from the GitHub baseline')


def curve_rows(runs):
    rows = []
    for run, _ in runs:
        seed = run['case']['seed']
        for point in run['evaluations']:
            used = point['traffic']['total_bytes']
            row = dict(seed=seed, partition=run['case']['partition'], arm='anchored',
                       round=point['round'], bytes=used, budget_enforced=True, within_byte_limit=used < BUDGET)
            for metric in ('encoder', 'native'):
                values = [client[metric] for client in point['clients']]
                for field in ('acc', 'nmi', 'ari', 'largest'):
                    row[f'{metric}_{field}'] = float(np.mean([value[field] for value in values]))
                row[f'{metric}_worst'] = min(value['acc'] for value in values)
                row[f'{metric}_max_largest'] = max(value['largest'] for value in values)
                row[f'{metric}_min_occupied'] = min(value['occupied'] for value in values)
            rows.append(row)
    return rows


def paired_row(row, other):
    acc, worst = 100 * float(other['encoder_acc']), 100 * float(other['encoder_worst'])
    used = int(other['bytes'])
    return dict(seed=row['seed'], partition=row['partition'], round=row['round'], method=row['arm'],
                baseline=other['arm'], method_acc_pct=100 * row['encoder_acc'], baseline_acc_pct=acc,
                acc_delta_pp=100 * row['encoder_acc'] - acc,
                method_worst_pct=100 * row['encoder_worst'], baseline_worst_pct=worst,
                worst_delta_pp=100 * row['encoder_worst'] - worst,
                method_bytes=row['bytes'], baseline_bytes=used, bytes_saved=used - row['bytes'],
                baseline_within_byte_limit=used < BUDGET)


def write_pairs(output, rows, historical):
    same_round, same_budget = [], []
    by_seed_round = {(r['seed'], r['round']): r for r in rows}
    for (seed, _, rnd), other in historical.curves.items():
        row = by_seed_round.get((seed, rnd))
        if row is not None:
            same_round.append(paired_row(row, other))

    final_round = max(r['round'] for r in rows)
    for seed, arm in historical.budget:
        row = by_seed_round.get((seed, final_round))
        if row is None:
            continue
        archived_budget = historical.budget[seed, arm]
        archived_round = int(archived_budget['last_under_budget_round'])
        archived_point = historical.curves[seed, arm, archived_round]
        if (row['bytes'] >= BUDGET or int(archived_budget['budget_bytes']) != BUDGET
                or int(archived_point['bytes']) != int(archived_budget['last_under_budget_bytes'])):
            raise ValueError(f'Invalid budget comparison for {seed} {arm}')
        same_budget.append(dict(**paired_row(row, archived_point), baseline_round=archived_round,
                                budget_bytes=BUDGET))

    shared_seeds = sorted({r['seed'] for r in same_budget})
    if not shared_seeds:
        raise ValueError('No matching seeds in the GitHub baseline')
    final_pairs = [r for r in same_round if r['round'] == final_round]
    summary = []
    for comparison, group in (('round_300', final_pairs), ('under_120_MB', same_budget)):
        for arm in sorted({r['baseline'] for r in group}):
            matched = [r for r in group if r['baseline'] == arm]
            if sorted(r['seed'] for r in matched) != shared_seeds:
                raise ValueError(f'Incomplete matched cases for {arm}: {comparison}')
            fields = ('method_acc_pct', 'baseline_acc_pct', 'acc_delta_pp', 'method_worst_pct',
                      'baseline_worst_pct', 'worst_delta_pp', 'method_bytes', 'baseline_bytes', 'bytes_saved')
            summary.append(dict(comparison=comparison, baseline=arm, seeds=','.join(map(str, shared_seeds)),
                                cases=len(matched), method_round=final_round,
                                baseline_round=matched[0].get('baseline_round', final_round),
                                **{field: mean(r[field] for r in matched) for field in fields}))

    files = {'paired.csv': same_round, 'github_budget_paired.csv': same_budget, 'github_comparison.csv': summary}
    for name, group in files.items():
        save_csv(output / name, group, tuple(group[0]))
    return {name: sha(output / name) for name in files}


def write_anchored_reports(output, results, historical):
    rows = curve_rows(results)
    save_csv(output / 'curves.csv', rows, tuple(rows[0]))
    reports = save_comparison_reports(output, rows, ['anchored'], 'esd', BUDGET)
    reports['curves.csv'] = sha(output / 'curves.csv')
    if historical is not None:
        for run, _ in results:
            historical.verify_run(run)
        reports.update(write_pairs(output, rows, historical))
    checksums = {f"{run['case']['seed']}_anchored.json": digest for run, digest in results}
    write(output / 'completed.json', dict(manifest_sha256=sha(output / 'manifest.json'), runs=checksums,
                                         report_sha256=reports['curves.csv'], reports=reports,
                                         completed_trajectories=len(checksums), planned_trajectories=len(results)))
