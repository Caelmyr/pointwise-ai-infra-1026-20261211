from random import Random

from ..observations.contracts import Feature
from ..observations.service import microbatches


def sample(rows, *, cut=4, padding=1, name='harbor-language'):
    return {
        'cycle': name,
        'pair': {'anchor': rows[0].key, 'positive': rows[1].key},
        'observations': {'width': len(rows[0].vec), 'samples': list(microbatches(rows, cut, padding))},
        'cutoff': 4,
    }


def case(cut=3, padding=4):
    rows = (
        Feature('radio-call', (1.0, 0.0), 1.0, 'deck', False),
        Feature('interval', (2.0, 0.0), 1.0, 'deck', False),
        Feature('interval-alias', (4.0, 0.0), 1.0, 'shore', False),
        Feature('ridge-hard', (1.0, 0.0), 1.0, 'ridge', True),
        Feature('marina-easy', (-2.0, 0.0), 1.0, 'marina', False),
    )
    result = sample(rows, cut=cut, padding=padding)
    result['links'] = [{'a': 'interval', 'b': 'interval-alias', 'observed': 4, 'reviewer': 'shore-review', 'approved': True}]
    return result


def generate(cardinality, seed):
    local = Random(seed)
    initial = [Feature('trainee', (1., 0., 0., 0.), 1.0, 'deck', False),
               Feature('matched', (2., 0., 0., 0.), 1.0, 'deck', False)]
    rows = []
    for index in range(cardinality):
        coords = tuple(local.randint(-24, 24) / 8 for _ in range(4))
        quality = local.randint(0, 6) / 2
        station = f'site-{local.randint(0, 7)}'
        rows.append(Feature(f'clip-{index:07}', coords, quality, station, index % 13 == 0))
    return tuple(initial + rows)
