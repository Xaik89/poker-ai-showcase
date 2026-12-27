"""Render one deterministic side-pot episode after the showdown."""

from .env import TableEnv
from .multiway import CALL, CHECK, RAISE, card_str, parse_card


def trace():
    cards = [parse_card(c) for c in "As Ad Kc Kd 2c 7d 3h 8s 9c Jd Qh".split()]
    deck = cards + [c for c in range(52) if c not in cards]
    env = TableEnv((1000, 5000, 5000), button=0, bb=200)
    turn = env.reset(deck=deck)
    start = turn.observation.start_stacks
    history = []
    for move, size in [(RAISE, 1000), (RAISE, 3000), (CALL, 0)] + [(CHECK, 0)] * 6:
        obs = turn.observation
        history.append((obs, move, size))
        turn = env.step(move, size)
    if not turn.terminated or sum(turn.rewards) != 0:
        raise ValueError("Invalid showdown")
    return start, history, turn.rewards


def render():
    start, history, rewards = trace()
    last = history[-1][0]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 358" role="img">',
        '<title>Three-seat showdown with a short all-in and a side pot</title>',
        '<rect width="880" height="358" rx="16" fill="#102735"/>',
        '<g font-family="system-ui, sans-serif" fill="#f3f7fb">',
        '<text x="32" y="40" font-size="22" font-weight="600">One episode · three seats</text>',
        '<text x="848" y="39" text-anchor="end" font-size="15" fill="#99cfc8">SYNTHETIC REPLAY</text>',
    ]
    board = "   ".join(card_str(c) for c in last.board)
    lines.append(f'<text x="32" y="78" font-size="18">Board    {board}</text>')
    lines.append(f'<text x="848" y="78" text-anchor="end" font-size="18">Pot   {last.pot:,} chips</text>')
    for x, label in zip([32, 139, 277, 416, 583, 745],
                        ["Seat", "Showdown", "Start", "Committed", "Awarded", "Reward"]):
        lines.append(f'<text x="{x}" y="122" fill="#9eb7c6" font-size="16">{label}</text>')
    for i, (obs, _, _) in enumerate(history[:3]):
        chips = last.committed[i]
        values = [obs.positions[i], " ".join(map(card_str, obs.hole)),
                  f"{start[i]:,}", f"{chips:,}", f"{chips + rewards[i]:,}", f"{rewards[i]:+,}"]
        y = 161 + 46*i
        lines.append(f'<path d="M32 {y-26}H848" stroke="#325261"/>')
        for x, value in zip([32, 139, 277, 416, 583, 745], values):
            color = "#eef5f9" if x != 745 else ("#62e4c2" if rewards[i] > 0 else "#ffb08d")
            lines.append(f'<text x="{x}" y="{y+3}" font-size="20" fill="{color}">{value}</text>')
    main = min(last.committed) * len(start)
    lines += [
        '<rect x="32" y="283" width="816" height="50" rx="7" fill="#1f4154"/>',
        f'<text x="52" y="315" font-size="17">Main pot   {main:,}</text>',
        f'<text x="310" y="315" font-size="17">Side pot   {last.pot-main:,}</text>',
        f'<text x="575" y="315" font-size="17">Sum of rewards   {sum(rewards)}</text>',
        '</g></svg>',
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
