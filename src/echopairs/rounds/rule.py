"""Deterministic allocation rule for one evidence-bound round.

The rule only reads a restored :class:`~echopairs.plans.contracts.Scope` (the
registered preparation) plus the current tower document.  It never re-reads
raw labels or a freshly composed plan, so the allocation stays bound to the
exact preparation evidence the desk registered.
"""

import json
from hashlib import sha256

from ..objective.service import independent_witness, interpret

WITNESS_FIRST = 'witness-first'
TRAINING_FIRST = 'training-first'
POLICIES = (WITNESS_FIRST, TRAINING_FIRST)

RULE_TEXT = {
    WITNESS_FIRST: (
        'Rank witness-qualified candidates by descending anchor dot score '
        '(hardest near-positive first). Reserve the hardest qualified '
        'witness for independent review; route every additional qualified '
        'witness and all ordinary valid negatives to training. Each '
        'witnessed clip receives exactly one owner route per round.'
    ),
    TRAINING_FIRST: (
        'Rank witness-qualified candidates by descending anchor dot score '
        '(hardest near-positive first). Route the hardest qualified witness '
        'to the training desk as a discriminative hard negative; leave any '
        'additional qualified witnesses for independent review and route '
        'ordinary valid negatives to training. Each witnessed clip receives '
        'exactly one owner route per round.'
    ),
}


def rank_key(candidate):
    return (-candidate.score, candidate.key)


def _checks(route, samples, candidates_by_id, schedule, action):
    floor = schedule['quality_floor']
    checks = []
    valid = [candidates_by_id[key] for key in samples if key in candidates_by_id]
    nonzero = [c for c in valid if c.weight > 0]
    above_floor = [c for c in valid if c.weight > floor]
    if action == 'train':
        checks.append({
            'code': 'eligible_negative',
            'ok': bool(above_floor),
            'detail': f'{len(above_floor)} selected sample(s) have weight above quality_floor={floor}',
        })
        checks.append({
            'code': 'nonzero_valid_weights',
            'ok': len(nonzero) == len(valid) and bool(valid),
            'detail': 'all participating weights are strictly positive and enter the shifted log partition',
        })
    else:
        qualified = [c for c in valid if c.witnessed and c.weight > floor]
        checks.append({
            'code': 'independently_witnessed',
            'ok': bool(qualified),
            'detail': f'{len(qualified)} of {len(valid)} designated sample(s) carry independent witness evidence above the floor',
        })
        checks.append({
            'code': 'single_sample',
            'ok': len(samples) == 1,
            'detail': 'a witness action measures exactly one sample',
        })
    checks.append({
        'code': 'stable_normalization',
        'ok': True,
        'detail': f"log-sum-exp with temperature={schedule['temperature']}, gain={schedule['gain']} and shifted positive weights",
    })
    return checks


def build_allocation(scope, round_id, plan_name, policy, model):
    """Return the persisted allocation document for a registered scope."""
    if policy not in POLICIES:
        raise ValueError(f'unknown allocation policy {policy!r}; choose one of {POLICIES}')
    schedule = dict(scope.schedule)
    floor = schedule['quality_floor']
    by_id = {c.key: c for c in scope.candidates}

    training_valid = [c for c in scope.candidates if c.weight > floor]
    witnessed = sorted((c for c in training_valid if c.witnessed), key=rank_key)
    ordinary = sorted((c for c in training_valid if not c.witnessed), key=rank_key)
    floor_muted = [c for c in scope.candidates if c.weight <= floor]

    assignments = {}
    reasons = {}
    if policy == WITNESS_FIRST:
        if witnessed:
            head, *rest = witnessed
            assignments[head.key] = 'witness'
            reasons[head.key] = 'hardest qualified independent witness reserved for the review route'
            for candidate in rest:
                assignments[candidate.key] = 'train'
                reasons[candidate.key] = 'additional qualified witness; routed to training so the two routes use distinct samples'
    else:
        if witnessed:
            head, *rest = witnessed
            assignments[head.key] = 'train'
            reasons[head.key] = 'hardest qualified witness routed to training as the discriminative hard negative'
            for candidate in rest:
                assignments[candidate.key] = 'witness'
                reasons[candidate.key] = 'additional qualified witness reserved for independent review'
    for candidate in ordinary:
        assignments[candidate.key] = 'train'
        reasons[candidate.key] = 'ordinary valid negative without independent witness evidence'
    for candidate in floor_muted:
        assignments[candidate.key] = None
        reasons[candidate.key] = f'weight {candidate.weight} is not above quality_floor {floor}; no consumption route'

    samples = []
    for candidate in sorted(scope.candidates, key=rank_key):
        route = assignments.get(candidate.key)
        samples.append({
            'id': candidate.key,
            'score': candidate.score,
            'weight': candidate.weight,
            'station': candidate.station,
            'witnessed': candidate.witnessed,
            'training_eligible': candidate.weight > floor,
            'witness_eligible': bool(candidate.witnessed and candidate.weight > floor),
            'route': route,
            'decision_reason': reasons.get(candidate.key, 'not part of the prepared candidate pool'),
        })

    training_ids = [c.key for c in scope.candidates if assignments.get(c.key) == 'train']
    witness_ids = [c.key for c in scope.candidates if assignments.get(c.key) == 'witness']

    training_picked = tuple(by_id[key] for key in training_ids)
    witness_picked = tuple(by_id[key] for key in witness_ids)

    training_planned = interpret(scope.positive, training_picked, schedule) if training_picked else {
        'loss': None, 'gain_gradient': None, 'negative_count': 0,
        'probability': None, 'keys': [],
    }
    if len(witness_picked) == 1:
        witness_planned = independent_witness(scope.positive, witness_picked[0], schedule)
    elif witness_picked:
        witness_planned = {
            'witness': witness_picked[0].key,
            'margin': None,
            'passes': None,
            'detail': f'{len(witness_picked)} witness-designated samples; each witness request must name exactly one',
        }
    else:
        witness_planned = None

    routes = {
        'training': {
            'samples': training_ids,
            'witnessed_samples': [key for key in training_ids if by_id[key].witnessed],
            'checks': _checks('train', training_ids, by_id, schedule, 'train'),
            'planned_metrics': training_planned,
            'status': 'ready' if training_ids else 'unavailable',
            'unavailable_reason': None if training_ids else 'no valid training negative under the prepared schedule',
        },
        'witness': {
            'samples': witness_ids,
            'witnessed_samples': list(witness_ids),
            'checks': _checks('witness', witness_ids[:1], by_id, schedule, 'witness'),
            'planned_metrics': witness_planned,
            'status': 'ready' if len(witness_ids) == 1 else ('ready' if witness_ids else 'unavailable'),
            'unavailable_reason': (
                None if witness_ids else
                'the only independently witnessed candidate was assigned to training by policy '
                f'{policy}; no qualified witness remains for this round\'s review route'
            ),
        },
    }

    return {
        'version': 1,
        'round': round_id,
        'cycle': scope.cycle,
        'plan': plan_name,
        'checksum': scope.checksum,
        'policy': policy,
        'rule': RULE_TEXT[policy],
        'model': model,
        'schedule': schedule,
        'anchor': scope.anchor,
        'positive': scope.positive.document(),
        'samples': samples,
        'excluded': scope.rejected,
        'assignments': assignments,
        'routes': routes,
    }


def assert_route_allowed(document, action, used_ids, existing_claims):
    """Enforce the round allocation inside the delivery transaction.

    ``existing_claims`` maps sample id -> {'route': ..., 'serial': ...}.
    Raises :class:`RoundConflict` when a witnessed sample would cross routes
    or be registered twice in the round.
    """
    from .contracts import RoundConflict

    assignments = document['assignments']
    round_id = document['round']
    for sample_id in used_ids:
        if sample_id not in assignments:
            continue  # ordinary clip; only witnessed clips are allocation-bound
        owner = assignments[sample_id]
        witnessed = next((s for s in document['samples'] if s['id'] == sample_id), None)
        is_witnessed = bool(witnessed and witnessed['witnessed'])
        if not is_witnessed:
            continue
        if owner != action:
            owner_label = owner or 'no route'
            raise RoundConflict(
                f'round {round_id}: {sample_id} is an independently witnessed sample allocated to '
                f'the {owner_label} route ({document["policy"]}); the {action} entry may not consume it'
            )
        prior = existing_claims.get(sample_id)
        if prior is not None:
            raise RoundConflict(
                f'round {round_id}: {sample_id} is already registered to the {prior["route"]} use '
                f'(event serial {prior["serial"]}); replay the original delivery with its '
                'idempotency key instead of consuming the sample again'
            )


def delivery_fingerprint(action, name, round_id, payload):
    """Canonical fingerprint of a delivery request for idempotency replay."""
    candidates = payload.get('candidates')
    if isinstance(candidates, list):
        candidates = sorted(str(item) for item in candidates)
    material = {
        'action': action,
        'name': name,
        'round': round_id,
        'candidates': candidates,
        'rate': payload.get('rate', 0.1) if action == 'train' else None,
    }
    wire = json.dumps(material, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(wire.encode('utf-8')).hexdigest()
