"""Small fixtures and checks of the committed evidence. Run without downloading Elliptic."""
import json
from pathlib import Path
import unittest

import numpy as np
from sklearn.metrics import average_precision_score

from elliptic_eval import incoming, masks, measure
from routing_eval import choose, evaluate, report_for, PROBES


def load(filename):
    return json.loads(Path(filename).read_text(encoding='utf8'))


class Bitcoin(unittest.TestCase):
    def test_split_excludes_unknowns_and_preserves_boundary(self):
        t = np.array([1, 34, 34, 35, 35, 49])
        y = np.array([1, -1, 0, 0, -1, 1])
        train, test = masks(t, y)
        self.assertEqual(np.flatnonzero(train).tolist(), [0, 2])
        self.assertEqual(np.flatnonzero(test).tolist(), [3, 5])
        self.assertFalse((train & test).any())

    def test_only_direct_predecessors_and_duplicates(self):
        x = np.array([[4.], [8.], [99.], [40.]])
        features = incoming(x, np.array([0, 1, 0, 2]), np.array([2, 2, 2, 3]))
        np.testing.assert_array_equal(features, [[0,0], [0,0], [2,6], [1,99]])

    def test_bad_endpoint(self):
        with self.assertRaises(ValueError):
            incoming(np.ones((2,1)), np.array([-1]), np.array([1]))

    def test_threshold_and_scores(self):
        y = np.array([1, 0, 1, 0])
        scores = np.array([.9, .6, .5, .1])
        m = measure(y, scores)
        self.assertEqual((m['missed'], m['false_positives'], m['true_positives']), (1, 1, 1))
        self.assertEqual(m['f1'], .5)
        self.assertAlmostEqual(m['average_precision'], average_precision_score(y, scores), places=5)

    def test_no_positive_labels(self):
        m = measure(np.array([0,0]), np.array([.2, .3]))
        self.assertIsNone(m['average_precision'])
        self.assertEqual(m['f1'], 0)

    def test_saved_report_margins(self):
        data = load('elliptic_report.json')
        self.assertEqual(data['nodes'], 203769)
        self.assertEqual(data['nodes'],data['train']+data['test']+data['unknown'])
        self.assertEqual(data['train_illicit']+data['test_illicit'],4545)
        self.assertEqual(set(data['models']), {'local','published','incoming'})
        for m in data['models'].values():
            overall = m['overall']
            self.assertEqual(overall['n'], data['test'])
            self.assertEqual(overall['illicit'], overall['true_positives']+overall['missed'])
            for k in ['n','illicit','true_positives','false_positives','missed']:
                self.assertEqual(overall[k], m['steps_35_42'][k]+m['steps_43_49'][k])
            denom = 2*overall['true_positives']+overall['missed']+overall['false_positives']
            self.assertAlmostEqual(overall['f1'], 2*overall['true_positives']/denom, places=5)


class Reply:
    def __init__(self, response):
        self.response=response

    def ask(self, prompt, tokens):
        return self.response


class ReportRouter(unittest.TestCase):
    def test_wrong_dataset_abstains(self):
        self.assertIsNone(report_for('Is this a real Bitcoin example?',Reply('UPI'),'BTC'))
        self.assertIsNone(report_for('Show shop results',Reply('BTC'),'UPI'))

    def test_only_exact_tool_tokens(self):
        self.assertEqual(choose(Reply('B'), 'question', ('BTC','UPI'), 'letters'), 'UPI')
        for key in ['unknown','BTC UPI','transfer','../secrets']:
            self.assertIsNone(report_for('question',Reply(key),'UPI'))

    def test_tool_results_isolated(self):
        self.assertEqual(report_for('shop',Reply('UPI'),'UPI'),load('report.json'))
        self.assertEqual(report_for('Bitcoin',Reply('BTC'),'BTC'),load('elliptic_report.json'))
        with self.assertRaises(ValueError):
            report_for('anything',Reply('UPI'),'other')

    def test_probe_design_balanced(self):
        for item in evaluate(Reply('A')).values():
            self.assertEqual(item['n'], 2*len(PROBES))
            for domain in ('UPI','BTC'):
                group = [r for r in item['rows'] if r['expected']==domain]
                self.assertEqual(len(group), len(PROBES))
                self.assertEqual(sum(r['first']==domain for r in group), len(group)//2)

    def test_saved_tool_scores(self):
        for method in load('routing_report.json').values():
            rows=method['rows']
            self.assertEqual(len(rows),method['n'])
            self.assertEqual(method['correct'],sum(r['choice']==r['expected'] for r in rows))
            self.assertEqual(method['abstentions'],sum(r['choice']=='abstain' for r in rows))
            self.assertGreater(method['median_ms'],0)
