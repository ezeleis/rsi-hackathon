"""Synthetic pairs for the model tests. Nothing here reads data/processed or data/raw."""
import random

from p3_drums.dataset import Pair
from p3_drums.vocab import Header, Hit

HDR = Header("THIN", "ADD", "NONE", False, 3)


def copy_pairs(n, seed=0, pass_rate=0.0):
    """Input: 0-2 bar-1 hits and 2-3 bar-2 hits; target: the bar-2 input hits. The target is a function of the input.

    The number of input hits varies, so the position of the output side varies too: a model cannot use the
    absolute position in place of the input.
    With ``pass_rate`` that share of pairs is PASS ON with an empty target (the off-switch rule).
    """
    rng = random.Random(seed)
    pairs = []
    for i in range(n):
        bar1 = [Hit(s, 0, 0, 4) for s in sorted(rng.sample([0, 8], rng.randrange(3)))]
        bar2 = [Hit(s, 0, rng.randrange(3), rng.choice([2, 5]))
                for s in sorted(rng.sample([16, 20, 24, 28], rng.choice([2, 3])))]
        pass_on = rng.random() < pass_rate
        pairs.append(Pair(Header("THIN", "ADD", "NONE", pass_on, rng.randrange(8)), bar1 + bar2,
                          [] if pass_on else list(bar2), f"c{i}"))
    return pairs


def independent_pairs(n, seed=0):
    """Same inputs as ``copy_pairs``; the target is drawn without looking at the input."""
    rng = random.Random(seed + 1000)
    outs = [[Hit(18, 0, 2, 3)], [Hit(22, 1, 2, 4)], []]
    return [Pair(p.header, p.inp, list(rng.choice(outs)), p.file_id) for p in copy_pairs(n, seed)]
