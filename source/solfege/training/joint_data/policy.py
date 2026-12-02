"""Balanced replay policy for the declared P/R condition grid."""
from collections import defaultdict

CYCLE=('replay','replay','fact','replay','replay','supplemental','replay','fact','replay','replay')
REPLAY_CYCLE=('P','R')*4


def build_policy(index):
    facts=defaultdict(set);levels={k:set() for k in ('P','R')};pairs=set()
    for e in index:
        if e['ref']['split'] != 'train':continue
        if e['pool']=='fact':facts[e['mode']].add(e['ref']['group_id'])
        if e['pool']=='replay':
            for k in levels:levels[k].add(e[k])
            pairs.add((e['P'], e['R']))
    rhythm5 = any(e['pool'] == 'rhythm5' and e['ref']['split'] == 'train' for e in index)
    cycle = list(CYCLE) * 2 if rhythm5 else list(CYCLE)
    if rhythm5:
        # 65% replay, 20% fact, 10% supplemental, 5% reviewed R5 draws.
        cycle[-1] = 'rhythm5'
    return dict(version='joint-balanced-pairs-r5-v1' if rhythm5 else 'joint-balanced-pairs-v3',
        cycle=cycle,replay_cycle=list(REPLAY_CYCLE),
        group_cap=128,supplemental_group_cap=8,
        fact_weights={k:1 for k in sorted(facts)},
        replay_levels={k:sorted(v) for k,v in levels.items()},
        replay_pairs=[list(pair) for pair in sorted(pairs)],
        general_modes=['major','natural_minor'],
        fact_sampling='uniform_available_modes',
        proportions_unit='draws_not_loss_tokens')
