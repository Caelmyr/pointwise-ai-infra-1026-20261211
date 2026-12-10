from math import fsum, log

from .contracts import Schedule
from .mathops import candidate, log_partition, logistic


def build_candidates(anchor, rows):
    return {row.key: candidate(anchor, row) for row in rows}


def interpret(positive, negatives, specification=None):
    schedule = Schedule.read(specification)
    selected = tuple(item for item in negatives if item.weight > schedule.floor)
    if not selected:
        return {'loss': None, 'gain_gradient': None, 'negative_count': 0, 'probability': None, 'keys': []}
    scores = [positive.score] + [item.score for item in selected]
    weights = [positive.weight] + [item.weight for item in selected]
    offset, log_sum, probabilities, _ = log_partition(scores, weights, schedule.gain, schedule.temperature)
    positive_value = schedule.gain * positive.score / schedule.temperature + log(positive.weight)
    gradient = fsum(p * (value - positive.score) for p, value in zip(probabilities, scores))
    return {
        'loss': offset - positive_value + log_sum,
        'gain_gradient': gradient / schedule.temperature,
        'negative_count': len(selected),
        'probability': probabilities[0],
        'keys': [item.key for item in selected],
    }


def independent_witness(positive, negative, specification=None):
    schedule = Schedule.read(specification)
    if not negative.witnessed or negative.weight <= schedule.floor:
        raise ValueError('negative does not have eligible witness evidence')
    margin = schedule.gain * (positive.score - negative.score) / schedule.temperature
    return {
        'witness': negative.key,
        'station': negative.station,
        'positive': positive.key,
        'margin': margin,
        'log_loss': logistic(-margin),
        'passes': margin > 0,
    }


def contrast_schedules(positive, negatives, schedules):
    if not isinstance(schedules, list) or not 1 <= len(schedules) <= 20:
        raise ValueError('provide 1 to 20 schedules')
    result = []
    for document in schedules:
        rule = Schedule.read(document)
        measured = interpret(positive, negatives, document)
        result.append({'temperature': rule.temperature, 'gain': rule.gain, 'quality_floor': rule.floor, **measured})
    return result


def marginal_effects(positive, negatives, specification=None):
    schedule = Schedule.read(specification)
    selected = tuple(item for item in negatives if item.weight > schedule.floor)
    baseline = interpret(positive, selected, specification)
    if not selected:
        return {'with_all': baseline, 'items': []}
    from math import fsum, log1p

    scores = tuple(item.score for item in (positive,) + selected)
    weights = tuple(item.weight for item in (positive,) + selected)
    _, _, masses, _ = log_partition(scores, weights, schedule.gain, schedule.temperature)
    details = []
    for observation, mass in zip(selected, masses[1:]):
        if mass < 1.0:
            delta = -log1p(-mass)
        else:
            complement = tuple(item for item in selected if item.key != observation.key)
            corrected = interpret(positive, complement, specification)
            delta = baseline['loss'] - (corrected['loss'] or 0.0)
        details.append({
            'candidate': observation.key, 'denominator_share': mass,
            'loss_without': max(0.0, baseline['loss'] - delta),
            'lost_signal': delta,
        })
    return {'with_all': baseline, 'items': details}


def gain_curve(positive, negatives, points):
    if not isinstance(points, list) or not 1 <= len(points) <= 100:
        raise ValueError('gain curve requires 1 to 100 points')
    result = []
    for point in points:
        schedule = {'gain': point}
        sample = interpret(positive, negatives, schedule)
        result.append({'gain': point, 'loss': sample['loss'], 'gradient': sample['gain_gradient']})
    return result


def compare_scores(positive, negatives, specification=None):
    setting = Schedule.read(specification)
    rows = []
    for negative in negatives:
        eligible = negative.weight > setting.floor
        rows.append({
            'clip': negative.key,
            'score_margin': (positive.score - negative.score) * setting.gain / setting.temperature,
            'positive_wins': (positive.score - negative.score) * setting.gain > 0,
            'eligible': eligible,
        })
    return rows
