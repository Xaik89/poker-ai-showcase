#!/usr/bin/env python3
"""Paired fixed-panel scorecard. All payouts and correction terms are in bb."""
import argparse
import json
import math
from statistics import NormalDist


def number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError('expected finite number')
    return float(x)


def unique(rows, key='id'):
    result = {}
    for row in rows:
        k = row[key]
        if k in result:
            raise ValueError(f'duplicate {key}: {k}')
        result[k] = row
    return result


def stats(values, scale=100):
    v = [number(x) for x in values]
    if len(v) < 2:
        raise ValueError('at least two independent hands required')
    m = sum(v) / len(v)
    se = math.sqrt(sum((x-m)**2 for x in v) / (len(v)-1) / len(v))
    return {'n': len(v), 'mean': scale*m, 'se': scale*se,
            'ci95': [scale*(m-1.959963984540054*se), scale*(m+1.959963984540054*se)]}


def check_state(row):
    if not isinstance(row['state'], str) or not row['state'].strip():
        raise ValueError('state must be a nonempty canonical commitment')


def check_roster(rows, roster):
    ids = list(roster)
    if len(set(ids)) != len(ids) or set(ids) != set(rows):
        raise ValueError('rows must match the exact unique frozen roster')


def paired(a, b, roster):
    roster = tuple(roster)
    a, b = unique(a), unique(b)
    check_roster(a, roster)
    check_roster(b, roster)
    if set(a) != set(b):
        raise ValueError('paired arms must have identical unique ids')
    for i in a:
        check_state(a[i]); check_state(b[i])
        if a[i]['state'] != b[i]['state']:
            raise ValueError(f'pre-fork state mismatch: {i}')
    return {field: {'a': stats([a[i][field] for i in a]),
                    'b': stats([b[i][field] for i in a]),
                    'b_minus_a': stats([number(b[i][field])-number(a[i][field]) for i in a])}
            for field in ('bb', 'bb_raked')}


def trigger(tape, trigger_ids, replay, roster, replay_ids):
    """Estimate a population delta and separately report finite-tape sampling SE.

    se_bb100 combines a plug-in population variance estimate for a random tape
    with the extra uncertainty from uniform trigger sampling without replacement.
    It assumes independent deals and zero effect outside the trigger set.
    For a fixed tape, only the latter uncertainty applies. It vanishes at k=N.
    """
    tape, replay = unique(tape), unique(replay)
    check_roster(tape, roster)
    check_roster(replay, replay_ids)
    ids = list(trigger_ids)
    if len(set(ids)) != len(ids) or not set(ids) <= set(tape):
        raise ValueError('trigger ids must be unique tape ids')
    if not set(replay) <= set(ids):
        raise ValueError('replay outside trigger set')
    if len(replay) < 2 or len(ids) > len(tape):
        raise ValueError('need at least two replay hands')
    for i in replay:
        check_state(tape[i]); check_state(replay[i])
        if tape[i]['state'] != replay[i]['state']:
            raise ValueError(f'pre-fork state mismatch: {i}')
    T, N, k = len(tape), len(ids), len(replay)
    p = N/T
    out = {'tape_hands': T, 'trigger_hands': N, 'played': k,
           'assumption': 'replay IDs are a preregistered uniform sample of triggers; zero delta outside trigger'}
    for field in ('bb', 'bb_raked'):
        d = [number(replay[i][field])-number(tape[i][field]) for i in replay]
        m = sum(d)/k
        s2 = sum((x-m)**2 for x in d)/(k-1)
        tape_var = (p*s2 + p*(1-p)*m*m)/T
        sampling_var = p*p*s2/k*(1-k/N)
        out[field] = {'delta_bb100': 100*p*m,
                      'se_bb100': 100*math.sqrt(tape_var + sampling_var),
                      'fixed_tape_se_bb100': 100*math.sqrt(sampling_var),
                      'per_trigger_bb': m}
    return out


def chance_term(candidate_values, realized_index):
    """Uniform chance correction. Mean V over possible cards minus V(realized card)."""
    values = [number(x) for x in candidate_values]
    if not values or not isinstance(realized_index, int) or isinstance(realized_index, bool) or not 0 <= realized_index < len(values):
        raise ValueError('invalid chance node')
    return sum(values)/len(values) - values[realized_index]


def corrected_chance(row):
    return number(row['bb']) + sum(chance_term(node['values'], node['realized_index']) for node in row['chance_nodes'])


def chance_pair(a, b, roster, a_nodes, b_nodes):
    """Score supplied pre-chance node values, never infer 6-player AIVAT validity."""
    roster = tuple(roster)
    a, b = unique(a), unique(b)
    check_roster(a, roster)
    check_roster(b, roster)
    if set(a) != set(b):
        raise ValueError('chance arms must contain every paired hand')
    for rows, expected in ((a, a_nodes), (b, b_nodes)):
        expected_keys = [(x['hand_id'], x['node_id']) for x in expected]
        actual_keys = [(i, n['node_id']) for i, row in rows.items() for n in row['chance_nodes']]
        if len(set(expected_keys)) != len(expected_keys) or len(set(actual_keys)) != len(actual_keys) or set(expected_keys) != set(actual_keys):
            raise ValueError('chance nodes must match the exact unique frozen node roster')
    deltas = []
    for i in a:
        check_state(a[i]); check_state(b[i])
        if a[i]['state'] != b[i]['state']:
            raise ValueError(f'pre-fork state mismatch: {i}')
        deltas.append(corrected_chance(b[i])-corrected_chance(a[i]))
    return {'label': 'provisional chance-only unit-beta; producer and pairing require independent validation',
            'delta_bb100': stats(deltas)}


def rollout(rows, roster):
    """Decision mean with uncertainty clustered by source hand."""
    if not rows:
        raise ValueError('no decisions')
    seen, groups = set(), {}
    for row in rows:
        key = (row['hand_id'], row['decision_id'])
        if key in seen:
            raise ValueError('duplicate decision')
        seen.add(key)
        groups.setdefault(row['hand_id'], []).append(number(row['delta']))
    expected = [(r['hand_id'], r['decision_id']) for r in roster]
    if len(set(expected)) != len(expected) or set(expected) != seen:
        raise ValueError('decisions must match the exact unique frozen roster')
    G, n = len(groups), len(rows)
    if G < 2:
        raise ValueError('at least two independent source hands required')
    mean = sum(sum(v) for v in groups.values())/n
    se = math.sqrt(G/(G-1)*sum((sum(v)-len(v)*mean)**2 for v in groups.values()))/n
    return {'decisions': n, 'source_hands': G, 'delta_bb_per_decision': mean,
            'se_clustered_by_hand': se, 'estimand': 'local decision A minus B, not full-policy bb/100'}


def mde(se, alpha=0.05, power=0.8, comparisons=1):
    se, alpha, power = number(se), number(alpha), number(power)
    if se < 0 or not 0 < alpha < 1 or not 0.5 <= power < 1 or not isinstance(comparisons, int) or isinstance(comparisons, bool) or comparisons < 1:
        raise ValueError('invalid MDE inputs')
    z = NormalDist()
    return (z.inv_cdf(1-alpha/(2*comparisons)) + z.inv_cdf(power))*se


def score(doc):
    result = {'units': 'bb/100 unless otherwise stated',
              'multiple_comparisons': 'Preregister the comparison family and adjustment. Selection on the same tape and optional stopping can bias inference; use fresh confirmation.'}
    if 'paired' in doc:
        result['paired_b_minus_a'] = paired(doc['paired']['a'], doc['paired']['b'], doc['paired']['roster'])
    if 'trigger' in doc:
        t = doc['trigger']
        result['trigger_replay'] = trigger(t['tape'], t['trigger_ids'], t['replay'], t['roster'], t['replay_ids'])
    if 'chance' in doc:
        c = doc['chance']
        if 'paired' in doc:
            for arm in ('a', 'b'):
                raw, corrected = unique(doc['paired'][arm]), unique(c[arm])
                if set(raw) != set(corrected) or any(raw[i]['state'] != corrected[i]['state'] or number(raw[i]['bb']) != number(corrected[i]['bb']) for i in raw):
                    raise ValueError('chance backing differs from paired raw payouts or state')
        result['chance'] = chance_pair(c['a'], c['b'], c['roster'], c['a_nodes'], c['b_nodes'])
    if 'rollout' in doc:
        result['rollout'] = rollout(doc['rollout']['rows'], doc['rollout']['roster'])
    if 'mde' in doc:
        result['mde_bb100'] = mde(**doc['mde'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', help='JSON scorecard input')
    args = parser.parse_args()
    with open(args.input) as f:
        data = json.load(f)
    print(json.dumps(score(data), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
