from collections import defaultdict

from ..aliases.service import resolve
from ..objective.contracts import Schedule
from ..objective.service import build_candidates
from ..observations.contracts import identifier
from ..observations.service import pair, read_batch
from .contracts import Scope


def compose(payload):
    if not isinstance(payload, dict):
        raise ValueError('plan must be an object')
    cycle = identifier(payload.get('cycle'), 'cycle')
    _, rows, _ = read_batch(payload.get('observations'))
    anchor, positive = pair(payload.get('pair'), rows)
    cutoff = payload.get('cutoff', 0)
    relationship = resolve(rows, payload.get('links', []), cutoff)
    family = relationship['clip_family']
    avoided = {family[anchor.key], family[positive.key]}
    scores = build_candidates(anchor, rows.values())
    rejected = defaultdict(list)
    eligible = {}
    for key in sorted(rows):
        if key in (anchor.key, positive.key):
            continue
        if family[key] in avoided:
            rejected['positive_alias'].append(key)
            continue
        if not rows[key].quality:
            rejected['zero_quality'].append(key)
            continue
        result = scores[key]
        group = family[key]
        other = eligible.get(group)
        if other is not None and (other.score, other.weight) >= (result.score, result.weight):
            rejected['duplicate_family'].append(key)
            continue
        if other is not None:
            rejected['duplicate_family'].append(other.key)
        eligible[group] = result
    candidates = tuple(sorted(eligible.values(), key=lambda row: (-row.score, row.key)))
    rule = Schedule.read(payload.get('schedule'))
    schedule = {'temperature': rule.temperature, 'gain': rule.gain, 'quality_floor': rule.floor}
    return Scope(cycle, anchor.key, scores[positive.key], candidates, dict(sorted(rejected.items())), cutoff, schedule)
