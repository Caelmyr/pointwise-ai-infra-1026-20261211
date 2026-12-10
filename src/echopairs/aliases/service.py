from collections import Counter

from ..observations.contracts import integer
from .components import Components
from .contracts import Link


def resolve(rows, links, cutoff):
    cutoff = integer(cutoff, 'evidence cutoff', 0, 2**53)
    if not isinstance(links, list) or len(links) > 50_000:
        raise ValueError('expected bounded alias evidence list')
    known = Components(rows)
    effective = {}
    ignored = Counter()
    for item in links:
        link = Link.read(item)
        if link.observed > cutoff:
            ignored['later'] += 1
            continue
        if link.left not in rows or link.right not in rows:
            ignored['unknown'] += 1
            continue
        key = (link.left, link.right, link.reviewer)
        prior = effective.get(key)
        if prior is None or link.observed > prior.observed:
            effective[key] = link
        elif link.observed == prior.observed and link.approved != prior.approved:
            raise ValueError('conflicting same-tick alias evidence')
    disputed = {(link.left, link.right) for link in effective.values() if not link.approved}
    accepted = []
    for link in sorted(effective.values(), key=lambda item: (item.left, item.right, item.reviewer)):
        if not link.approved:
            ignored['disapproved'] += 1
        elif (link.left, link.right) in disputed:
            ignored['disputed'] += 1
        else:
            known.union(link.left, link.right)
            accepted.append(link.document())
    groups = known.partition()
    return {
        'groups': groups,
        'clip_family': {key: group for group, members in groups.items() for key in members},
        'eligible_links': accepted,
        'ignored': dict(sorted(ignored.items())),
    }


def compare_evidence(rows, before, after, cutoff):
    a, b = resolve(rows, before, cutoff), resolve(rows, after, cutoff)
    membership_a, membership_b = a['clip_family'], b['clip_family']
    return {
        'first': a['groups'],
        'second': b['groups'],
        'changed': [key for key in sorted(rows) if membership_a[key] != membership_b[key]],
        'edge_count_delta': len(b['eligible_links']) - len(a['eligible_links']),
    }


def why_related(rows, links, cutoff, source, destination):
    from collections import defaultdict, deque

    if source not in rows or destination not in rows:
        raise KeyError('missing relation endpoint')
    observed = resolve(rows, links, cutoff)
    neighbors = defaultdict(set)
    for item in observed['eligible_links']:
        neighbors[item['a']].add(item['b'])
        neighbors[item['b']].add(item['a'])
    opened = deque([source])
    previous = {source: None}
    while opened and destination not in previous:
        node = opened.popleft()
        for child in sorted(neighbors[node]):
            if child not in previous:
                previous[child] = node
                opened.append(child)
    path = []
    node = destination
    if node in previous:
        while node is not None:
            path.append(node)
            node = previous[node]
    return {'source': source, 'destination': destination, 'linked': bool(path), 'path': path[::-1]}


def station_overlap(rows, links, cutoff):
    groups = resolve(rows, links, cutoff)['groups']
    crossings = []
    for family, members in groups.items():
        stations = sorted({rows[member].station for member in members})
        if len(stations) > 1:
            crossings.append({'family': family, 'stations': stations, 'member_count': len(members)})
    return crossings


def component_sizes(rows, links, cutoff):
    evidence = resolve(rows, links, cutoff)
    count = Counter(map(len, evidence['groups'].values()))
    return [{'size': size, 'components': count[size]} for size in sorted(count)]


def relation_transitions(rows, evidence, cutoffs, tracked):
    if not isinstance(cutoffs, list) or not 1 <= len(cutoffs) <= 50:
        raise ValueError('expected 1 to 50 evidence cutoffs')
    if not isinstance(tracked, list) or len(tracked) > 100:
        raise ValueError('tracked clips must be a bounded list')
    checkpoints = sorted({integer(cutoff, 'evidence cutoff', 0, 2**53) for cutoff in cutoffs})
    if any(name not in rows for name in tracked):
        raise ValueError('tracked clips require existing observations')
    results = []
    prior = {}
    for tick in checkpoints:
        result = resolve(rows, evidence, tick)
        group = result['clip_family']
        label = {name: group[name] for name in tracked}
        change = [name for name in tracked if prior.get(name) != label[name]]
        results.append({
            'cutoff': tick,
            'families': label,
            'changed': change,
            'accepted_edges': len(result['eligible_links']),
        })
        prior = label
    return results
