from copy import deepcopy
from random import Random

import numpy as np
import pytest

from pokerlab.benchmark import Protocol, collect, digest, summarize, validate
from pokerlab.env import TableEnv, sample_action
from pokerlab.report import build, verify
from pokerlab.variance import cross_fit, se_of


@pytest.mark.parametrize("players", range(2, 7))
def test_zero_control_and_seat_balance(players):
    spec = Protocol(10, 51, players, same_stream=True)
    rows = collect(spec)
    Random(14).shuffle(rows)
    report = summarize(spec, rows)
    assert report["episodes"] == 20 * players
    assert report["paired"]["b_minus_a"] == {"n": 10, "mean": 0., "se": 0., "ci95": [0., 0.]}


@pytest.mark.parametrize("bad", ["drop", "duplicate", "seat", "extra", "short", "state", "pay", "swap"])
def test_replay_rejects_corruption(bad):
    spec = Protocol(4)
    rows = collect(spec)
    row = rows[0]
    if bad == "drop":
        rows.pop()
    elif bad == "duplicate":
        rows.append(deepcopy(row))
    elif bad == "seat":
        row["actions"][0][0] += 1
    elif bad == "extra":
        row["actions"].append([0, "f", 0])
    elif bad == "short":
        row["actions"].pop()
    elif bad == "state":
        row["state"] = "other"
    elif bad == "pay":
        row["payouts"][0] += 1
    elif bad == "swap":
        row["payouts"][0] += 1
        row["payouts"][1] -= 1
    with pytest.raises(ValueError):
        validate(spec, rows)


def test_digest_and_score_are_checked_independently():
    bundle = build(Protocol(5))
    assert verify(bundle, regenerate=True) == bundle["summary"]
    bundle["summary"]["episodes"] += 1
    with pytest.raises(ValueError, match="Digest"):
        verify(bundle)
    bundle["manifest"]["summary"] = digest(bundle["summary"])
    with pytest.raises(ValueError, match="Score"):
        verify(bundle)


def test_deal_cluster_not_decision_count():
    assert se_of([1, 1, -1, -1], [0, 0, 1, 1]) == pytest.approx(1.)
    with pytest.raises(ValueError):
        se_of([1, 1], [0, 0])


def test_cross_fitting_groups_all_rotations():
    ids = np.repeat(np.arange(10), 6)
    x = np.random.default_rng(9).normal(size=(len(ids), 1))
    y = 2 + 3 * x[:, 0]
    corrected, beta = cross_fit(y, x, ids)
    np.testing.assert_allclose(corrected, 2)
    y[ids % 2 == 0] += x[ids % 2 == 0, 0]
    _, changed = cross_fit(y, x, ids)
    np.testing.assert_allclose(beta[0], changed[0])
    assert beta[1][0] != pytest.approx(changed[1][0])


def test_multiway_mask_and_observation_isolation():
    first, second = TableEnv(), TableEnv()
    a = first.reset(deck=list(range(52)))
    changed_hole = TableEnv().reset(deck=[0, 1] + list(range(51, 1, -1)))
    assert a == changed_hole
    # Preserve both hands for the turn switch, change only the future board.
    b = second.reset(deck=[0, 1, 2, 3] + list(range(51, 3, -1)))
    assert a == b
    assert a.mask == (True, False, True, True)
    a.observation.stacks[0] = 0
    a.observation.positions[1] = "corrupt"
    with pytest.raises(ValueError):
        first.step("k")
    with pytest.raises(ValueError):
        first.step("r", 1)
    assert first.step("c") == second.step("c")
    assert first.step("k").observation.board != second.step("k").observation.board


def test_two_interleaved_episodes_match_solo_replay():
    def episode(seed):
        env = TableEnv((500, 750, 1000, 1000), ante=5)
        rng = Random(seed)
        turn = env.reset(seed=seed)
        yield turn
        while not turn.terminated:
            turn = env.step(*sample_action(turn, rng))
            yield turn
        with pytest.raises(RuntimeError):
            env.step("c")

    left, right = episode(3), episode(8)
    first = next(left)
    assert list(right) == list(episode(8))
    assert [first, *left] == list(episode(3))


def test_uncontested_short_blind_runs_out_without_decision():
    result = TableEnv((100, 4), bb=20).reset(seed=3)
    assert result.terminated and sum(result.rewards) == 0
    assert max(result.rewards) <= 4


def test_forced_antes_can_end_a_hand():
    turn = TableEnv((3, 4, 5), ante=5).reset(seed=0)
    assert turn.terminated and not any(turn.mask) and sum(turn.rewards) == 0


def test_rendered_trace_has_two_pots_and_no_unrevealed_cards():
    from xml.etree import ElementTree
    from pokerlab.trace import render, trace
    _, history, rewards = trace()
    assert rewards == (2000, 1000, -3000)
    assert [len(record[0].board) for record in history] == [0, 0, 0, 3, 3, 4, 4, 5, 5]
    ElementTree.fromstring(render())
