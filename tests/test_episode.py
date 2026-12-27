import json
from pathlib import Path

import numpy as np

from pokerlab.episode import CARDS, HERO, VILLAIN, frames
from pokerlab.gym_env import HeadsUpEnv


def test_offline_replay_matches_gym():
    data = list(frames())
    html = (Path(__file__).resolve().parents[1] / "docs" / "episode.html").read_text(encoding="utf-8")
    assert json.loads(html.split("const frames = ")[1].split(";")[0]) == data
    assert [f["pot"] for f in data] == [1.5, 4., 6., 24., 24.]
    assert [f["reward"] for f in data] == [0., 0., 0., 0., 12.]
    assert [f["mask"][0] for f in data] == [1, 0, 1, 0, 0]
    assert data[-1]["stacks"] == [188., 188.]
    assert data[-1]["board"] == ["3d", "7s", "9h", "2c", "Jh"]
    other = iter(VILLAIN)
    env = HeadsUpEnv(opponent=lambda *_: next(other))
    obs, _ = env.reset(seed=17, options={"cards": CARDS})
    reward, end = 0., False
    for step, frame in enumerate(data):
        assert obs["action_mask"].tolist() == frame["mask"]
        assert np.count_nonzero(obs["features"]) == frame["nonzero"]
        assert frame["reward"] == reward and frame["terminated"] == end
        if not end:
            assert frame["opponent"] == []
            assert frame["action"] == HERO[step]
            obs, reward, end, truncated, _ = env.step(frame["action"])
            assert not truncated
    assert len(data) == 5 and end and reward == 12.
    assert next(other, None) is None
