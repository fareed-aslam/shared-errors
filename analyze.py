"""Secondary analyses use the same predictions. No refitting or threshold search."""
from pathlib import Path
import argparse
import csv
import json
from experiment import write_csv


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def matched(rows, target):
    """Keep panels in descending order of agreement, random ties in expectation."""
    prev = prev_bad = 0.
    for row in sorted(rows, key=lambda r: -int(r['threshold'])):
        coverage = float(row['coverage_pct'])
        bad = float(row['wrong_accepted_pct'])
        if coverage >= target:
            keep = (target-prev)/(coverage-prev)
            accepted_bad = prev_bad + keep*(bad-prev_bad)
            return dict(target_coverage_pct=target, boundary_votes=row['threshold'],
                        fraction_at_boundary=round(keep,6),
                        wrong_accepted_pct=round(accepted_bad,6),
                        error_among_accepted_pct=round(100*accepted_bad/target,6))
        prev, prev_bad = coverage, bad
    raise ValueError('Target exceeds the coverage available at 3 of 5')


def analyze(out):
    summaries, equal = [], []
    for seed in [2632,42,2027]:
        folder = out if seed==2632 else out / ('seed_'+str(seed))
        assert json.loads((folder/'run.json').read_text())['seed']==seed
        rows = read(folder/'summary.csv')
        for damage in ('columns','rows'):
            for arm in ('shared','independent'):
                part = [r for r in rows if r['assignment']==arm and r['damage']==damage]
                summaries.append(dict(seed=seed,**next(r for r in part if r['threshold']=='5')))
                for target in (40,70):
                    equal.append(dict(seed=seed,damage=damage,assignment=arm,**matched(part,target)))
    write_csv(out/'sensitivity.csv',summaries)
    write_csv(out/'matched_coverage.csv',equal)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results'))
    analyze(parser.parse_args().out)
