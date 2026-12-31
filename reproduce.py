"""Rebuild all offline evidence from the bundled scikit-learn data."""
import argparse
import json
import tempfile
from pathlib import Path
from experiment import run
from analyze import analyze
from llm_audit import make_cases, build_tasks, expected, score
from figures import plot


def reproduce(out):
    run(out, 2632)
    for seed in (42,2027):
        with tempfile.TemporaryDirectory() as temp:
            run(temp, seed)
            dst=out/f'seed_{seed}'
            dst.mkdir(exist_ok=True)
            for filename in ('run.json','summary.csv','paired_gaps.csv','single_models.csv'):
                (dst/filename).write_bytes((Path(temp)/filename).read_bytes())
    analyze(out)
    plot(out)
    cases=make_cases(out/'votes.csv')
    (out/'reviewer_cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    tasks=build_tasks(cases)
    baselines={
        'always_abstain':score(tasks,['X']*len(tasks))[0],
        'ignore_source_ids':score(tasks,[expected(dict(t,source_ids='ABCDE')) for t in tasks])[0],
    }
    (out/'rule_baselines.json').write_text(json.dumps(baselines,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('results'))
    reproduce(parser.parse_args().out)
