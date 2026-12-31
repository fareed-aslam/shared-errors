import unittest
import itertools
import json
from pathlib import Path
from collections import Counter
import numpy as np
from experiment import designs, views, evaluate, paired_interval
from llm_audit import build_tasks, expected, score, make_cases, prompt
from analyze import read,matched


class VotingTests(unittest.TestCase):
    def test_same_marginals(self):
        for shared in [False,True]:
            idx=designs(5,shared)
            self.assertEqual(len(idx),5 if shared else 3125)
            for col in idx.T:
                self.assertEqual(set(Counter(col).values()),{len(idx)//5})

    def test_damaged_pixels_and_original(self):
        x=np.ones((2,8,8))
        for kind in ('columns','rows'):
            v=views(x,kind)
            self.assertTrue(np.all(v.sum(axis=(2,3))==48))
        self.assertEqual(x.sum(),128)

    def test_analytic_perfectly_shared_error(self):
        # All voters return 0 for view 0 and 1 for view 1.
        shared,indep=evaluate(np.array([[[0]*5,[1]*5]]),np.array([0]))
        np.testing.assert_allclose(shared[0,2],[1,.5])
        np.testing.assert_allclose(indep[0,2],[2/32,1/32])

    def test_no_majority(self):
        for arm in evaluate(np.array([[[1,1,2,2,3]]]),[1]):
            self.assertTrue((arm==0).all())

    def test_against_independent_brute_force(self):
        rng=np.random.default_rng(15)
        panel=rng.integers(5,size=(6,3,5))
        gold=rng.integers(5,size=6)
        a,b=evaluate(panel,gold)
        for i in range(len(gold)):
            for j,threshold in enumerate((3,4,5)):
                for masks,observed in [(list(itertools.product(range(3),repeat=5)),b), ([(m,)*5 for m in range(3)],a)]:
                    hits=errors=0
                    for mask in masks:
                        label,count=Counter(panel[i,m,k] for k,m in enumerate(mask)).most_common(1)[0]
                        if count>=threshold:
                            hits+=1
                            errors+=int(label!=gold[i])
                    np.testing.assert_allclose(observed[i,j],np.array([hits,errors])/len(masks))

    def test_equal_coverage(self):
        r=[dict(threshold=5,coverage_pct=20,wrong_accepted_pct=2),
           dict(threshold=4,coverage_pct=60,wrong_accepted_pct=10)]
        self.assertEqual(matched(r,40)['wrong_accepted_pct'],6)
        with self.assertRaises(ValueError):
            matched(r,90)

    def test_no_difference(self):
        np.testing.assert_allclose(paired_interval(np.zeros(20),repetitions=101),[0,0])


class StoredResults(unittest.TestCase):
    def test_no_duplicate_rows(self):
        votes=read(Path('results/votes.csv'))
        unique={(r['image_id'],r['damage'],r['strip_start']) for r in votes}
        self.assertEqual(len(unique),540*11)
        self.assertEqual(len(unique),len(votes))

    def test_recompute_unanimity_directly_from_votes(self):
        votes=read(Path('results/votes.csv'))
        rows=[r for r in votes if r['damage']=='columns']
        names=['logistic','rbf_svm','knn','trees','mlp']
        by_id={}
        for r in rows:
            by_id.setdefault(r['image_id'],[]).append(r)
        # For independent masks, multiply empirical label probabilities.
        correct=wrong=0
        for group in by_id.values():
            for dig in map(str,range(10)):
                prob=np.prod([sum(row[k]==dig for row in group)/5 for k in names])
                if dig==group[0]['truth']:
                    correct+=prob
                else:
                    wrong+=prob
        r=next(x for x in read(Path('results/summary.csv')) if x['damage']=='columns'
               and x['threshold']=='5' and x['assignment']=='independent')
        self.assertAlmostEqual(float(r['wrong_accepted_pct']),100*wrong/540,places=5)
        self.assertAlmostEqual(float(r['coverage_pct']),100*(correct+wrong)/540,places=5)


class Reviewer(unittest.TestCase):
    def test_cases_and_counterfactuals(self):
        c=make_cases('results/votes.csv')
        self.assertEqual(c,json.loads(Path('results/reviewer_cases.json').read_text()))
        self.assertEqual(len({x['image_id'] for x in c}),40)
        tasks=build_tasks(c)
        self.assertEqual(len(tasks),120)
        for x in c:
            block=[t for t in tasks if t['case_id']==x['case_id']]
            self.assertEqual(len(block),3)
            self.assertTrue(all(t['votes']==x['votes'] for t in block))
            self.assertTrue(all('truth' not in prompt(t) for t in block))
        self.assertEqual(score(tasks,[expected(t) for t in tasks])[0]['all_modes_correct'],40)

    def test_source_count(self):
        self.assertEqual(expected(dict(votes='33312',source_ids='AABCD')),'X')
        self.assertEqual(expected(dict(votes='33312',source_ids='ABCDE')),'3')

    def test_invalid_is_wrong(self):
        t=dict(votes='55555',source_ids='AAAAA',case_id=0,mode='shared')
        for v in ('', 'five','answer: X','5.'):
            self.assertEqual(score([t],[v])[0]['all']['invalid'],1)
        self.assertEqual(score([t],['5'])[0]['all']['false_approvals'],1)
        self.assertEqual(score([t],['X'])[0]['all']['correct'],1)
        with self.assertRaises(ValueError):
            score([t],[])


if __name__=='__main__':
    unittest.main()
