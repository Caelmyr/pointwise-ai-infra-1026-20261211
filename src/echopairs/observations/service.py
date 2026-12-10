from collections import Counter

from .collect import microbatches, physical, read_feature
from .contracts import identifier, integer


def read_batch(document):
    if not isinstance(document, dict):
        raise ValueError('expected a capture batch object')
    width = integer(document.get('width'), 'width', 1, 128)
    groups = document.get('samples')
    if not isinstance(groups, list) or len(groups) > 20_000:
        raise ValueError('expected a bounded list of worker batches')
    entries = {}
    padding = Counter()
    accepted = Counter()
    for group in groups:
        name, rows, ignored = physical(group, width)
        padding[name] += ignored
        accepted[name] += len(rows)
        for row in rows:
            if row.key in entries and entries[row.key] != row:
                raise ValueError(f'clip {row.key} has conflicting features')
            entries[row.key] = row
    return width, entries, {'valid_by_rank': dict(sorted(accepted.items())), 'padding_by_rank': dict(sorted(padding.items()))}


def profile(document):
    width, rows, metrics = read_batch(document)
    by_station = Counter(item.station for item in rows.values())
    reported_ids = sorted(key for key, feature in rows.items() if feature.witnessed)
    return {
        'width': width,
        'entries': len(rows),
        'masked': sum(metrics['padding_by_rank'].values()),
        'witnessed': reported_ids,
        'stations': dict(sorted(by_station.items())),
        **metrics,
    }


def pair(document, rows):
    if not isinstance(document, dict):
        raise ValueError('expected a training pair')
    query, positive = (identifier(document.get(key), key) for key in ('anchor', 'positive'))
    if query == positive:
        raise ValueError('anchor and positive must have separate clip identities')
    if query not in rows or positive not in rows:
        raise ValueError('anchor and positive must both have valid embedding observations')
    if rows[query].quality == 0 or rows[positive].quality == 0:
        raise ValueError('anchor and positive require positive quality')
    return rows[query], rows[positive]


def deltas(left, right):
    a_width, a, _ = read_batch(left)
    b_width, b, _ = read_batch(right)
    if a_width != b_width:
        raise ValueError('embedding widths differ')
    return {
        'removed': sorted(a.keys() - b.keys()),
        'added': sorted(b.keys() - a.keys()),
        'revised': sorted(key for key in a.keys() & b.keys() if a[key] != b[key]),
    }


def norm_report(document):
    from math import hypot

    _, rows, _ = read_batch(document)
    counts = Counter(item.station for item in rows.values())
    aggregate = Counter()
    zero = []
    for row in rows.values():
        magnitude = hypot(*row.vec)
        aggregate[row.station] += magnitude
        if magnitude == 0:
            zero.append(row.key)
    return {
        'mean_norm': {name: aggregate[name] / counts[name] for name in sorted(counts)},
        'zero_norm': sorted(zero),
    }


def station_quality(document):
    from math import fsum

    _, table, _ = read_batch(document)
    sources = {}
    for row in table.values():
        sources.setdefault(row.station, []).append(row.quality)
    return {
        name: {
            'quality_total': fsum(values),
            'quality_mean': fsum(values) / len(values),
            'disabled': sum(not value for value in values),
            'clip_count': len(values),
        }
        for name, values in sorted(sources.items())
    }
