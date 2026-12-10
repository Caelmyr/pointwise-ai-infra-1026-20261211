from collections import Counter
from random import Random

from ..aliases.service import compare_evidence, resolve
from ..observations.contracts import integer
from ..observations.service import deltas, profile, read_batch
from ..plans.service import prepare
from .contracts import generate, sample
from .measurement import measure


def benchmark(size, seed, passes):
    size = integer(size, 'size', 1, 45_000)
    observations = generate(size, seed)
    input_ = sample(observations, cut=75, padding=8)
    report = measure(lambda: prepare(input_)['diagnostics'], size, passes)
    report['seed'] = seed
    return report


def replay(size, seed, passes):
    size = integer(size, 'size', 1, 4000)
    passes = integer(passes, 'passes', 1, 150)
    examples = generate(size, seed)
    reference = prepare(sample(examples, cut=43))
    local = Random(seed ^ 0xA11C)
    differences = []
    for run in range(passes):
        width = local.randint(1, min(93, size))
        payload = sample(examples, cut=width, padding=8)
        groups = payload['observations']['samples']
        local.shuffle(groups)
        for packet in groups:
            for index, bit in enumerate(packet['mask']):
                if bit == '0':
                    packet['rows'][index] = {'id': 'bad-padding', 'vector': ['invalid']}
        current = prepare(payload)
        if current != reference:
            differences.append({'run': run, 'width': width, 'checksum': current['checksum']})
    return {'equal': not differences, 'runs': passes, 'disagreements': differences, 'expected': reference['checksum']}


def audit(payload):
    capture = payload.get('observations')
    _, entries, _ = read_batch(capture)
    evidence = resolve(entries, payload.get('links', []), payload.get('cutoff', 0))
    sources = Counter(value.station for value in entries.values() if value.witnessed)
    counts = sorted((len(group) for group in evidence['groups'].values()), reverse=True)
    output = {
        'capture': profile(capture), 'evidence': evidence,
        'eligibility': prepare(payload), 'witness_sources': dict(sources), 'group_sizes': counts,
    }
    return output


def compare_captures(payload):
    before = payload.get('before')
    after = payload.get('after')
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise ValueError('expected two capture plans')
    first = prepare(before)
    second = prepare(after)
    observations = deltas(before.get('observations'), after.get('observations'))
    _, rows, _ = read_batch(after.get('observations'))
    proof = compare_evidence(rows, before.get('links', []), after.get('links', []), after.get('cutoff', 0))
    return {'first': first, 'second': second, 'observations': observations, 'evidence_change': proof}


def provenance(payload):
    from ..aliases.service import station_overlap, why_related
    from ..observations.service import norm_report

    document = payload.get('observations')
    _, rows, _ = read_batch(document)
    links = payload.get('links', [])
    cutoff = payload.get('cutoff', 0)
    report = {'norms': norm_report(document), 'cross_station': station_overlap(rows, links, cutoff)}
    if 'from' in payload and 'to' in payload:
        report['path'] = why_related(rows, links, cutoff, payload['from'], payload['to'])
    return report


def block_scale(size, seed, passes):
    from math import log2

    size = integer(size, 'size', 1, 20_000)
    small = benchmark(size, seed, passes)
    large = benchmark(size * 2, seed, passes)
    factor = large['p95_ms'] / max(1e-8, small['p95_ms'])
    return {
        'sizes': [size, 2 * size],
        'p95_ratio': factor,
        'latency_exponent': log2(factor),
        'bytes_per_clip': [small['peak_bytes'] / size, large['peak_bytes'] / (2 * size)],
        'small': small, 'large': large,
    }


def capture_quality(payload):
    from ..aliases.service import component_sizes
    from ..observations.service import station_quality

    observations = payload.get('observations')
    _, table, _ = read_batch(observations)
    return {
        'stations': station_quality(observations),
        'equivalence_sizes': component_sizes(table, payload.get('links', []), payload.get('cutoff', 0)),
    }


def compare_numeric_after_repack(payload):
    _, rows, _ = read_batch(payload.get('observations'))
    from ..observations.service import microbatches

    order = [rows[key] for key in sorted(rows, reverse=True)]
    width = payload['observations']['width']
    batches = list(microbatches(order, payload.get('batch_size', 7), 8))
    packed = dict(payload, observations={'width': width, 'samples': batches})
    first, second = prepare(payload), prepare(packed)
    return {
        'original': first['checksum'],
        'repacked': second['checksum'],
        'equal': first == second,
        'physical_frames': sum(len(part['mask']) for part in batches),
        'logical_clips': len(rows),
    }


def relation_history(body):
    from ..aliases.service import relation_transitions

    _, rows, _ = read_batch(body.get('observations'))
    return relation_transitions(rows, body.get('links', []), body.get('cutoffs'), body.get('clips'))
