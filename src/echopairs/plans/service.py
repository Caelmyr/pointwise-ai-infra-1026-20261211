from ..objective.service import contrast_schedules, interpret
from ..observations.contracts import identifier
from .composer import compose


def prepare(payload):
    scope = compose(payload)
    objective = interpret(scope.positive, scope.candidates, scope.schedule)
    return {'scope': scope.content(), 'checksum': scope.checksum, 'diagnostics': objective}


def select(scope, names):
    if not isinstance(names, list) or len(names) > 10_000:
        raise ValueError('selection must be a list of candidate ids')
    chosen = {identifier(name, 'candidate') for name in names}
    candidates = {row.key: row for row in scope.candidates}
    unknown = chosen - candidates.keys()
    if unknown:
        raise ValueError(f'ineligible candidates {sorted(unknown)}')
    return tuple(item for item in scope.candidates if item.key in chosen)


def timeline(payload):
    cutoffs = payload.get('cutoffs')
    if not isinstance(cutoffs, list) or not 1 <= len(cutoffs) <= 50:
        raise ValueError('supply 1 to 50 cutoffs')
    stages = []
    for cutoff in sorted(set(cutoffs)):
        scope = compose(dict(payload, cutoff=cutoff))
        stages.append({
            'cutoff': cutoff,
            'checksum': scope.checksum,
            'candidates': [row.key for row in scope.candidates],
            'excluded': scope.rejected,
            'loss': interpret(scope.positive, scope.candidates, scope.schedule)['loss'],
        })
    return stages


def schedules(payload):
    result = compose(payload)
    return contrast_schedules(result.positive, result.candidates, payload.get('schedules'))


def candidate_effects(payload):
    from ..objective.service import marginal_effects

    selection = compose(payload)
    return marginal_effects(selection.positive, selection.candidates, selection.schedule)


def compare_subsets(payload):
    scope = compose(payload)
    first = select(scope, payload.get('left'))
    second = select(scope, payload.get('right'))
    first_score = interpret(scope.positive, first, scope.schedule)
    second_score = interpret(scope.positive, second, scope.schedule)
    first_ids = {item.key for item in first}
    second_ids = {item.key for item in second}
    return {
        'before': first_score, 'after': second_score,
        'shared': sorted(first_ids & second_ids),
        'entering': sorted(second_ids - first_ids),
        'leaving': sorted(first_ids - second_ids),
    }


def evaluate_curve(payload):
    from ..objective.service import gain_curve

    scope = compose(payload)
    selection = payload.get('candidates')
    recorded = scope.candidates if selection is None else select(scope, selection)
    return {'cycle': scope.cycle, 'curve': gain_curve(scope.positive, recorded, payload.get('points'))}


def score_margins(payload):
    from ..objective.service import compare_scores

    scope = compose(payload)
    return {
        'anchor': scope.anchor,
        'cutoff': scope.cutoff,
        'margins': compare_scores(scope.positive, scope.candidates, scope.schedule),
    }


def dry_run_payload(payload):
    scope = compose(payload)
    picked = select(scope, payload.get('candidates'))
    return {
        'subset': [item.document() for item in picked],
        'checksum': scope.checksum,
        'diagnostics': interpret(scope.positive, picked, scope.schedule),
    }
