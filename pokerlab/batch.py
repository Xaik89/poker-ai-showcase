"""Batched HUNL environment in torch (CPU or GPU): the same game, actions and observation as heads_up.Game.

All state is tensors over N games, so one step advances every unfinished game at once. Showdown winners are
computed at deal time on the CPU (the board is fixed in advance), everything else stays on the device.
"""
import numpy as np
import torch

from . import heads_up as hunl

STACK, SB, BB = hunl.STACK, hunl.SB, hunl.BB
NA, MAXS, HF = hunl.N_ACTIONS, hunl.MAX_PER_STREET, hunl.HIST_FEATS
FRAC = torch.tensor([0.0, 0.0, 0.5, 1.0, 2.0, 0.0])
BOARD_AT = torch.tensor(hunl.BOARD_AT)
HIST_OFF = 108
SCAL_OFF = HIST_OFF + 4 * MAXS * HF


class Env:
    def __init__(self, cards, device):
        """cards: n x 9 numpy (SB hole, BB hole, board)."""
        cards = hunl.evaluator.validate(cards)
        n = len(cards)
        self.n, self.dev = n, device
        self.cards = torch.as_tensor(cards, device=device, dtype=torch.long)
        sd = np.concatenate([cards[:, 0:2], cards[:, 4:9]], axis=1), np.concatenate([cards[:, 2:4], cards[:, 4:9]], axis=1)
        s0, s1 = hunl.evaluator.evaluate(sd[0]), hunl.evaluator.evaluate(sd[1])
        self._sd_sign = torch.as_tensor(np.sign(s0 - s1), device=device, dtype=torch.float32)
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=device, dtype=dt)
        self.contrib = torch.tensor([SB, BB], device=device).repeat(n, 1)
        self.sc = self.contrib.clone()
        self.street = z(n, dt=torch.long)
        self.to_act = z(n, dt=torch.long)
        self.acted = z(n, dt=torch.long)
        self.done = z(n, dt=torch.bool)
        self.folded = torch.full((n,), -1, device=device, dtype=torch.long)
        self.h_actor = torch.full((n, 4, MAXS), -1, device=device, dtype=torch.long)
        self.h_act = z(n, 4, MAXS, dt=torch.long)
        self.h_amt = z(n, 4, MAXS)
        self.h_cnt = z(n, 4, dt=torch.long)
        self.ar = torch.arange(n, device=device)
        self.frac = FRAC.to(device)
        self.board_at = BOARD_AT.to(device)

    def _mine(self, x):
        return x[self.ar, self.to_act]

    def _theirs(self, x):
        return x[self.ar, 1 - self.to_act]

    def legal(self):
        to_call = self._theirs(self.sc) - self._mine(self.sc)
        left = STACK - self._mine(self.contrib)
        opp_left = STACK - self._theirs(self.contrib)
        pot = self.contrib.sum(1)
        m = torch.zeros(self.n, NA, device=self.dev, dtype=torch.bool)
        m[:, 0] = to_call > 0
        m[:, 1] = True
        can = (left > to_call) & (opp_left > 0)
        for a in (2, 3, 4):
            m[:, a] = can & (to_call + self.frac[a] * (pot + to_call) < left)
        m[:, 5] = can
        m[self.done] = False
        return m

    def obs(self):
        n, p = self.n, self.to_act
        x = torch.zeros(n, hunl.OBS_DIM, device=self.dev)
        hole = torch.stack([self.cards[self.ar, p * 2], self.cards[self.ar, p * 2 + 1]], 1)
        x.scatter_(1, hole, 1.0)
        shown = torch.arange(5, device=self.dev)[None, :] < self.board_at[self.street][:, None]
        board_idx = 52 + self.cards[:, 4:9]
        x.scatter_(1, board_idx, shown.float())
        x[self.ar, 104 + self.street] = 1.0
        filled = self.h_actor >= 0
        me = (self.h_actor == p[:, None, None]) & filled
        h = torch.zeros(n, 4, MAXS, HF, device=self.dev)
        h[..., 0] = me.float()
        h[..., 1] = (filled & ~me).float()
        h[..., 2:2 + NA] = torch.nn.functional.one_hot(self.h_act, NA).float() * filled[..., None]
        h[..., 2 + NA] = self.h_amt.clamp(max=5.0) * filled
        x[:, HIST_OFF:SCAL_OFF] = h.reshape(n, -1)
        pot = self.contrib.sum(1)
        to_call = self._theirs(self.sc) - self._mine(self.sc)
        x[:, SCAL_OFF + 0] = p.float()
        x[:, SCAL_OFF + 1] = pot / STACK
        x[:, SCAL_OFF + 2] = to_call / pot.clamp(min=1.0)
        x[:, SCAL_OFF + 3] = (STACK - self._mine(self.contrib)) / STACK
        x[:, SCAL_OFF + 4] = (STACK - self._theirs(self.contrib)) / STACK
        x[:, SCAL_OFF + 5] = self.acted.float()
        x[self.done] = 0
        return x

    def step(self, a):
        """Validate the whole batch before mutation; finished rows require padding action 1."""
        if not isinstance(a, torch.Tensor) or a.shape != (self.n,):
            raise ValueError("Expected one action per batch row")
        if a.device != self.cards.device or a.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer actions on the environment device")
        if torch.any((a < 0) | (a >= NA)):
            raise ValueError("Action ID out of range")
        a = a.long()
        allowed = self.legal()[self.ar, a]
        if torch.any((~self.done & ~allowed) | (self.done & (a != 1))):
            raise ValueError("Illegal action or non-neutral finished-row padding")
        live = ~self.done
        if torch.any(live & (self.h_cnt[self.ar, self.street] >= MAXS)):
            raise ValueError("History capacity exceeded; update the observation schema")
        p = self.to_act
        to_call = self._theirs(self.sc) - self._mine(self.sc)
        left = STACK - self._mine(self.contrib)
        pot = self.contrib.sum(1)
        put = torch.where(a == 1, torch.minimum(to_call, left),
                          torch.where(a == 5, left, to_call + self.frac[a] * (pot + to_call)))
        fold = live & (a == 0)
        act = live & (a != 0)
        put = torch.where(act, put, torch.zeros_like(put))
        # history (fold rows too)
        s, c = self.street, self.h_cnt[self.ar, self.street]
        w = live & (c < MAXS)
        ci = c.clamp(max=MAXS - 1)
        self.h_actor[self.ar[w], s[w], ci[w]] = p[w]
        self.h_act[self.ar[w], s[w], ci[w]] = a[w]
        self.h_amt[self.ar[w], s[w], ci[w]] = (put / pot)[w]
        self.h_cnt[self.ar[live], s[live]] += 1
        self.folded = torch.where(fold, p, self.folded)
        self.done = self.done | fold
        self.contrib[self.ar, p] += put
        self.sc[self.ar, p] += put
        self.acted = torch.where(act, self.acted + 1, self.acted)
        self.to_act = torch.where(act, 1 - p, p)
        close = act & (a == 1) & (self.acted >= 2)
        end = close & ((self.contrib.max(1).values >= STACK) | (self.street == 3))
        nxt = close & ~end
        self.done = self.done | end
        self.street = torch.where(nxt, self.street + 1, self.street)
        self.sc = torch.where(nxt[:, None], torch.zeros_like(self.sc), self.sc)
        self.acted = torch.where(nxt, torch.zeros_like(self.acted), self.acted)
        self.to_act = torch.where(nxt, torch.ones_like(self.to_act), self.to_act)

    def payoffs(self):
        """Seat-0 winnings in bb (valid once all games are done)."""
        if not self.done.all():
            raise ValueError("Unfinished batch")
        sd = self.contrib.min(1).values * self._sd_sign
        return torch.where(self.folded == 0, -self.contrib[:, 0],
                           torch.where(self.folded == 1, self.contrib[:, 1], sd))
