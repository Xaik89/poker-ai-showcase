import numpy as np
import pytest

from pokerlab.gym_env import HeadsUpEnv


def test_masked_episodes():
    env = HeadsUpEnv()
    rng = np.random.default_rng(42)
    for seed in range(128):
        obs, info = env.reset(seed=seed)
        for _ in range(64):
            assert env.observation_space.contains(obs)
            action = rng.choice(np.flatnonzero(obs["action_mask"]))
            obs, reward, done, truncated, info = env.step(action)
            assert not truncated and not info
            if done:
                assert -200 <= reward <= 200
                assert not obs["features"].any() and not obs["action_mask"].any()
                break
            assert reward == 0
        assert done


def test_seed_replays_both_seats():
    env = HeadsUpEnv()
    def trace():
        obs, _ = env.reset(seed=56)
        result = []
        while True:
            result.append(obs["features"].tobytes())
            obs, reward, done, _, _ = env.step(1)
            if done:
                return result, reward

    assert trace() == trace()


def test_malformed_actions_do_not_advance():
    env = HeadsUpEnv()
    initial, _ = env.reset(seed=9)
    with pytest.raises(ValueError):
        env.step(-1)
    assert env.step(0)[1:4] == (-.5, True, False)
    with pytest.raises(RuntimeError):
        env.step(1)
    assert initial["action_mask"].any()


def test_opponent_receives_only_own_view():
    def other(features, mask, rng):
        assert list(np.flatnonzero(features[:52])) == [2, 3]
        assert features[52:104].sum() in (0, 3, 4, 5)
        features[:] = 0
        return 1

    env = HeadsUpEnv(other)
    env.reset(options={"cards": np.arange(9)})
    obs, _, done, _, _ = env.step(1)
    assert not done
    assert list(np.flatnonzero(obs["features"][:52])) == [0, 1]
    assert obs["features"][52:104].sum() == 3


@pytest.mark.parametrize("failure", ["illegal", "exception"])
def test_opponent_failure_requires_reset(failure):
    def broken(features, mask, rng):
        if failure == "illegal":
            return -1
        raise TimeoutError("Opponent timed out")

    env = HeadsUpEnv(broken)
    initial, _ = env.reset(seed=12)
    with pytest.raises(ValueError if failure == "illegal" else TimeoutError):
        env.step(1)
    with pytest.raises(RuntimeError, match="Reset"):
        env.step(1)
    replay, _ = env.reset(seed=12)
    np.testing.assert_array_equal(initial["features"], replay["features"])
    assert env.step(0)[1:4] == (-.5, True, False)
