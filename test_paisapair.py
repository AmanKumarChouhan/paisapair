"""Run with python -m unittest -v. No network or model download required."""
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from agents import SOURCES, acceptable, retrieve, review
from graph import LinkNet, batch, experiment
from simulator import Transfer, Case, simulate, matched_pair, encode


class FakeModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.prompts = []

    def ask(self, prompt, tokens):
        self.prompts.append(prompt)
        return next(self.responses)


class Data(unittest.TestCase):
    def test_same_sender_different_peers(self):
        a,b = matched_pair()
        x, p = encode(a.history, a.proposed)
        z, q = encode(b.history, b.proposed)
        np.testing.assert_array_equal(x,z)
        np.testing.assert_array_equal(p[:,:3],q[:,:3])
        self.assertFalse(np.allclose(p,q))

    def test_future_and_same_time_edges_ignored(self):
        a = matched_pair()[0]
        noise = [Transfer(t,'other','B',1) for t in (0,1,99)]
        for x,y in zip(encode(a.history, a.proposed), encode(list(a.history)+noise,a.proposed)):
            np.testing.assert_array_equal(x,y)

    def test_peer_features_stop_before_peer_transfer(self):
        a = matched_pair()[0]
        late = Transfer(-1,'X','N0',100000)
        np.testing.assert_array_equal(encode(a.history,a.proposed)[1],
                                      encode(a.history+(late,),a.proposed)[1])

    def test_account_sets_disjoint(self):
        seen = set()
        for c in simulate(n=3000):
            accounts = {s for t in c.history for s in [t.src,t.dst]}
            self.assertTrue(accounts.isdisjoint(seen))
            seen.update(accounts)

    def test_graph_order_invariant(self):
        c = matched_pair()[0]
        other = Case('other',c.history[::-1],c.proposed,1,'hidden')
        a,b = LinkNet(True)(*batch([c,other]))
        torch.testing.assert_close(a,b)

    def test_empty_graph(self):
        c = Case('new',(),Transfer(0,'A','B',1),0,'new')
        self.assertTrue(torch.isfinite(LinkNet(True)(*batch([c]))).all())
        self.assertIsNone(review(c, FakeModel('A'))['question'])

    def test_reproducible_ablation(self):
        out = experiment()
        expected = json.loads(Path('report.json').read_text())
        for name in ('sender','graph'):
            self.assertAlmostEqual(out[name]['average_precision'],expected[name]['average_precision'],delta=.01)
            self.assertEqual(out[name]['true_positives']+out[name]['missed'],out['test_positives'])
        self.assertEqual(*out['sender']['pair'])
        self.assertLess(*out['graph']['pair'])


class Agents(unittest.TestCase):
    def test_reference_lookup(self):
        for query, target in [('forwarding funds','relay'), ('payee details','payee'),
                              ('wholesale supplier','supplier'),('commission offer','commission')]:
            self.assertEqual(retrieve(query)[0][0],target)

    def test_out_of_scope(self):
        self.assertEqual(retrieve('weather forecast'),[])

    def test_tool_order_and_citations(self):
        for k, tool in [('A','sender receipts'),('B','peer timing')]:
            model = FakeModel(k, 'Is there a supplier invoice?', 'Is there a supplier invoice?')
            result = review(matched_pair()[0], model)
            self.assertEqual(result['evidence'][0]['tool'],tool)
            self.assertTrue(result['generated'])
            self.assertIn('supplier',result['sources'])
            self.assertEqual(result['basis'],'supplier')
            self.assertEqual(len(model.prompts),3)
            self.assertIn('wholesale supplier', model.prompts[-1])

    def test_unsafe_output_and_unknown_tool(self):
        r = review(matched_pair()[1],FakeModel('send money','What is the account number?',
                                              'Is this a fraudulent transfer?'))
        self.assertEqual(r['first_choice'],'fallback')
        self.assertIsNone(r['question'])

    def test_revise(self):
        r=review(matched_pair()[0],FakeModel('B','block transfer','Is there a supplier invoice?'))
        self.assertTrue(r['generated'])

    def test_saved_generation(self):
        for r in json.loads(Path('reviews.json').read_text()):
            self.assertTrue(r['generated'])
            self.assertIn(r['basis'], r['sources'])
            notes = [s for s in SOURCES if s[0] == r['basis']]
            self.assertTrue(acceptable(r['question'],notes))
