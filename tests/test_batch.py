import numpy as np
import pytest
torch = pytest.importorskip("torch")

from pokerlab import heads_up as hunl, batch as vhunl
CheckedGame, CheckedEnv = hunl.Game, vhunl.Env


def test_late_history_present_scalar_and_batch():
    cards=np.arange(9);g=CheckedGame(cards);v=CheckedEnv(cards[None,:],'cpu')
    for a in [2]*7+[1]:g.step(a);v.step(torch.tensor([a]))
    x=g.obs();h=x[108:108+16*9].reshape(16,9)
    assert h[:8,:2].sum()==8 and h[6,4]==1 and h[7,3]==1
    np.testing.assert_allclose(v.obs()[0].numpy(),x,atol=1e-6)
    assert hunl.OBS_DIM==690


def test_scalar_invalid_actions_do_not_mutate():
    for bad in [-1,6,1.5,True,None]:
        g=CheckedGame(np.arange(9));before=g.obs().copy()
        with pytest.raises(ValueError):g.step(bad)
        np.testing.assert_array_equal(g.obs(),before)
    g.step(5);before=g.obs().copy()
    with pytest.raises(ValueError):g.step(4)
    np.testing.assert_array_equal(g.obs(),before)


def test_batch_rejection_is_atomic_and_padding_explicit():
    env=CheckedEnv(np.tile(np.arange(9),(2,1)),'cpu');env.step(torch.tensor([1,5]))
    before=env.obs().clone()
    for bad in [torch.tensor([3,4]),torch.tensor([1,-1]),torch.tensor([1.,1.]),torch.tensor([1])]:
        with pytest.raises(ValueError):env.step(bad)
        assert torch.equal(before,env.obs())
    env.step(torch.tensor([3,0]))
    with pytest.raises(ValueError):env.step(torch.tensor([1,0]))
    env.step(torch.tensor([1,1]))


def test_capacity_fails_before_mutation():
    g=CheckedGame(np.arange(9));g.hist[0]=[(0,2,1.)]*hunl.MAX_PER_STREET
    with pytest.raises(ValueError,match='capacity'):g.step(1)
    assert g.contrib==[.5,1.]
    env=CheckedEnv(np.tile(np.arange(9),(2,1)),'cpu');env.h_cnt[1,0]=hunl.MAX_PER_STREET
    before=env.contrib.clone()
    with pytest.raises(ValueError,match='capacity'):env.step(torch.tensor([1,1]))
    assert torch.equal(before,env.contrib)

@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_independent_batch_rows_match_scalar_games(device):
    torch.set_num_threads(1)
    rng = np.random.default_rng(7331)
    cards = hunl.deal(128, rng)
    batch = CheckedEnv(cards, device)
    games = [CheckedGame(row) for row in cards]
    with pytest.raises(ValueError):
        batch.payoffs()
    for _ in range(64):
        np.testing.assert_array_equal(batch.done.cpu().numpy(), [g.done for g in games])
        np.testing.assert_array_equal(batch.legal().cpu().numpy(), [g.legal() for g in games])
        if all(g.done for g in games):
            break
        features = batch.obs().cpu().numpy()
        moves = []
        for i, game in enumerate(games):
            if game.done:
                assert not features[i].any()
                moves.append(1)
                continue
            np.testing.assert_allclose(features[i], game.obs(), atol=1e-6)
            moves.append(int(rng.choice(np.flatnonzero(game.legal()))))
            game.step(moves[-1])
        batch.step(torch.tensor(moves, device=device))
    np.testing.assert_allclose(batch.payoffs().cpu().numpy(), hunl.payoffs(games))
