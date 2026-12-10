from math import exp, fsum, log

from .contracts import Candidate


def dot(left, right):
    if len(left) != len(right):
        raise ValueError('query and observation dimensions differ')
    return fsum(a * b for a, b in zip(left, right))


def candidate(anchor, row):
    return Candidate(row.key, dot(anchor.vec, row.vec), row.quality, row.station, row.witnessed)


def log_partition(scores, weights, gain, temperature):
    active = tuple((score, weight) for score, weight in zip(scores, weights) if weight > 0)
    if not active:
        raise ValueError('cannot normalize empty positive mass')
    shifted = [gain * score / temperature + log(weight) for score, weight in active]
    offset = max(shifted)
    raised = [exp(item - offset) for item in shifted]
    summed = fsum(raised)
    probabilities = [value / summed for value in raised]
    log_sum = log(summed)
    mean = fsum(probability * example[0] for probability, example in zip(probabilities, active))
    return offset, log_sum, probabilities, mean


def logistic(margin):
    from math import log1p

    if margin <= 0:
        return log1p(exp(margin))
    return margin + log1p(exp(-margin))
