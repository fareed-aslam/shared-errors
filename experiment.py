"""Measure false consensus under shared versus independently drawn input damage."""
import argparse
import csv
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def classifiers(seed):
    return {
        "logistic": LogisticRegression(max_iter=1500),
        "rbf_svm": SVC(kernel="rbf"),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "trees": ExtraTreesClassifier(n_estimators=160, random_state=seed, n_jobs=1),
        "mlp": MLPClassifier(hidden_layer_sizes=(64,), solver="lbfgs",
                             max_iter=1000, random_state=seed),
    }


def views(images, damage):
    """[image, mask, 8, 8]. Zero one two-pixel strip, never change the label."""
    if damage == "clean":
        return images[:, None].copy()
    if damage not in ("columns", "rows"):
        raise ValueError(damage)
    out = np.repeat(images[:, None], 5, axis=1)
    for mask, start in enumerate(range(1, 6)):
        if damage == "columns":
            out[:, mask, :, start:start+2] = 0
        else:
            out[:, mask, start:start+2, :] = 0
    return out


def designs(k, shared):
    """Each row specifies the mask index received by each of five voters."""
    if shared:
        return np.repeat(np.arange(k)[:, None], 5, axis=1)
    return np.asarray(list(itertools.product(range(k), repeat=5)), dtype=int)


def tally(panel, gold, assignments):
    """Return one [accept, wrong_accept] probability pair per image and threshold.

    Exact enumeration avoids treating Monte Carlo replicates as new images.
    A candidate with >=3 votes is unique, so ties below three always abstain.
    """
    out = np.empty((len(panel), 3, 2))
    for i, (answers, truth) in enumerate(zip(panel, gold)):
        votes = answers[assignments, np.arange(5)]
        # Count only labels the five classifiers actually proposed.
        counts = np.stack([(votes == v).sum(axis=1) for v in np.unique(votes)], axis=1)
        best = counts.max(axis=1)
        right = (votes == truth).sum(axis=1)
        for j, threshold in enumerate((3, 4, 5)):
            accepted = best >= threshold
            out[i, j] = accepted.mean(), (accepted & (right < threshold)).mean()
    return out


def paired_interval(deltas, seed=712, repetitions=5000):
    """Percentage point gap. Each draw resamples original test image IDs."""
    rng = np.random.default_rng(seed)
    means = []
    for i in range(0, repetitions, 100):
        ix = rng.integers(len(deltas), size=(min(100, repetitions-i), len(deltas)))
        means.extend(deltas[ix].mean(axis=1))
    return np.quantile(means, [.025, .975]) * 100


def evaluate(panel, gold):
    k = panel.shape[1]
    matched = tally(panel, gold, designs(k, True))
    independent = tally(panel, gold, designs(k, False))
    return matched, independent


def pct(x):
    return round(float(x)*100, 6)


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out, seed=2632):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    data = load_digits()
    images, y = data.images / 16.0, data.target
    tr, te = train_test_split(np.arange(len(y)), test_size=0.30,
                              random_state=seed, stratify=y)
    te.sort()
    assert not set(tr).intersection(te)
    models = classifiers(seed)
    votes, stats, by_image, gaps, individuals = [], [], [], [], []
    with threadpool_limits(limits=1):
        for clf in models.values():
            clf.fit(images[tr].reshape(len(tr), -1), y[tr])
        for damage in ("clean", "columns", "rows"):
            masked = views(images[te], damage)
            k = masked.shape[1]
            panel = np.stack([m.predict(masked.reshape(-1,64)).reshape(len(te), k)
                              for m in models.values()], axis=-1)
            for idx, name in enumerate(models):
                individuals.append(dict(damage=damage, model=name,
                                        error_pct=pct((panel[:,:,idx]!=y[te,None]).mean())))
            for ii, img_id in enumerate(te):
                for m in range(k):
                    votes.append(dict(image_id=img_id, truth=y[img_id], damage=damage,
                                      strip_start=m+1 if k>1 else "",
                                      **dict(zip(models, panel[ii,m]))))
            shared, separate = evaluate(panel, y[te])
            for j, t in enumerate((3, 4, 5)):
                diff = shared[:,j,1] - separate[:,j,1]
                low, high = paired_interval(diff)
                gaps.append(dict(damage=damage, threshold=t, gap_pp=pct(diff.mean()),
                                 lo95_pp=round(float(low),6), hi95_pp=round(float(high),6)))
                for name, arr, masks in [('shared',shared,k),('independent',separate,k**5)]:
                    a, b = arr[:,j].mean(axis=0)
                    stats.append(dict(damage=damage,threshold=t,assignment=name,
                                      images=len(te), combinations_per_image=masks,
                                      coverage_pct=pct(a),wrong_accepted_pct=pct(b),
                                      correct_accepted_pct=pct(a-b),
                                      error_among_accepted_pct=pct(b/a) if a else ''))
                for i, img_id in enumerate(te):
                    by_image.append(dict(damage=damage,threshold=t,image_id=img_id,
                        shared_coverage=shared[i,j,0],shared_wrong=shared[i,j,1],
                        independent_coverage=separate[i,j,0],independent_wrong=separate[i,j,1]))
    for name, rows in [('summary',stats),('paired_gaps',gaps),('per_image',by_image),
                       ('votes',votes),('single_models',individuals)]:
        write_csv(out/(name+'.csv'),rows)
    meta = dict(seed=seed, python=platform.python_version(), numpy=np.__version__,
                sklearn=sklearn.__version__, n_train=len(tr), n_test=len(te),
                classifiers=list(models), bootstrap_seed=712, bootstrap_draws=5000,
                test_ids=te.tolist())
    (out/'run.json').write_text(json.dumps(meta, indent=2)+'\n')
    print('Written to',out)
    for row in gaps:
        print(row)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=2632)
    ap.add_argument('--out',type=Path,default=Path('results'))
    args=ap.parse_args()
    run(args.out, args.seed)
