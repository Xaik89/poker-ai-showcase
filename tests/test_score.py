import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pokerlab import score


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.a = [{'id': i, 'state': f'seed-seat-{i}', 'bb': 0, 'bb_raked': -1} for i in range(4)]
        self.b = [dict(r, bb=x, bb_raked=x-1) for r, x in zip(self.a, [1, -1, 3, -3])]

    def test_real_cli_matches_paired_and_trigger_reference(self):
        data = {'paired': {'a': self.a, 'b': self.b, 'roster': list(range(4))},
                'trigger': {'tape': self.a, 'trigger_ids': [0, 1], 'replay': self.b[:2], 'roster': list(range(4)), 'replay_ids': [0, 1]},
                'mde': {'se': 2.61}}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'input.json'; p.write_text(json.dumps(data))
            result = json.loads(subprocess.check_output([sys.executable, str(Path(score.__file__)), str(p)]))
        self.assertEqual(result['paired_b_minus_a']['bb']['b_minus_a']['mean'], 0)
        self.assertAlmostEqual(result['paired_b_minus_a']['bb']['b_minus_a']['se'], 100*math.sqrt(20/3/4))
        # T=4, N=k=2, mean=0, sample variance=2.
        self.assertAlmostEqual(result['trigger_replay']['bb']['se_bb100'], 50)
        self.assertEqual(result['trigger_replay']['bb']['fixed_tape_se_bb100'], 0)
        self.assertAlmostEqual(result['mde_bb100'], 7.3121, places=3)

    def test_trigger_sampling_without_replacement(self):
        result = score.trigger(self.a, range(4), self.b[:2], range(4), [0, 1])
        # Four triggers, two replayed, sample variance 2 and sampling fraction 1/2.
        self.assertAlmostEqual(result['bb']['fixed_tape_se_bb100'], 100*math.sqrt(.5))
        self.assertAlmostEqual(result['bb']['se_bb100'], 100)

    def test_incomplete_duplicate_and_state_mismatch_rejected(self):
        with self.assertRaises(ValueError): score.paired(self.a, self.b[:-1], range(4))
        with self.assertRaises(ValueError): score.paired(self.a, self.b + self.b[:1], range(4))
        bad = [dict(r) for r in self.b]; bad[0]['state'] = 'other'
        with self.assertRaises(ValueError): score.paired(self.a, bad, range(4))
        nulls = [dict(r, state=None) for r in self.a]
        with self.assertRaises(ValueError): score.paired(nulls, nulls, range(4))
        with self.assertRaises(ValueError): score.trigger(self.a, [0, 0], self.b[:2], range(4), [0, 1])

    def test_chance_zero_mean_and_all_hands_fallback(self):
        self.assertAlmostEqual(sum(score.chance_term([1, 2, 6], i) for i in range(3)), 0)
        a = [dict(r, chance_nodes=[]) for r in self.a]
        b = [dict(r, chance_nodes=[]) for r in self.b]
        b[0]['chance_nodes'] = [{'node_id': 'flop', 'values': [1, 3], 'realized_index': 0}]
        result = score.chance_pair(a, b, range(4), [], [{'hand_id': 0, 'node_id': 'flop'}])
        self.assertEqual(result['delta_bb100']['n'], 4)
        self.assertEqual(result['delta_bb100']['mean'], 25)
        with self.assertRaises(ValueError): score.chance_pair(a, b[:-1], range(4), [], [{'hand_id': 0, 'node_id': 'flop'}])
        with self.assertRaises(ValueError): score.chance_pair(a, b, range(4), [], [])
        b[0]['chance_nodes'].append(b[0]['chance_nodes'][0])
        with self.assertRaises(ValueError): score.chance_pair(a, b, range(4), [], [{'hand_id': 0, 'node_id': 'flop'}])

    def test_chance_backing_must_match_paired_payout(self):
        a = [dict(r, chance_nodes=[]) for r in self.a]
        b = [dict(r, chance_nodes=[]) for r in self.b]
        b[0]['bb'] += 1
        document = {'paired': {'a': self.a, 'b': self.b, 'roster': list(range(4))},
                    'chance': {'a': a, 'b': b, 'roster': list(range(4)),
                               'a_nodes': [], 'b_nodes': []}}
        with self.assertRaises(ValueError): score.score(document)

    def test_rollout_clusters_and_mde(self):
        rows = [{'hand_id': 1, 'decision_id': 1, 'delta': 1},
                {'hand_id': 1, 'decision_id': 2, 'delta': 1},
                {'hand_id': 2, 'decision_id': 1, 'delta': -1}]
        roster = [{k: row[k] for k in ('hand_id', 'decision_id')} for row in rows]
        r = score.rollout(rows, roster)
        self.assertAlmostEqual(r['delta_bb_per_decision'], 1/3)
        self.assertAlmostEqual(r['se_clustered_by_hand'], 8/9)
        self.assertGreater(score.mde(1, comparisons=5), score.mde(1))
        with self.assertRaises(ValueError): score.mde(1, power=0.01)
        with self.assertRaises(ValueError): score.rollout(rows + rows[:1], roster)
        with self.assertRaises(ValueError): score.rollout(rows[:-1], roster)

if __name__ == '__main__':
    unittest.main()
