from .contracts import Feature, identifier, number


def read_feature(record, width):
    if not isinstance(record, dict):
        raise ValueError('feature must be an object')
    raw = record.get('vector')
    if not isinstance(raw, list) or len(raw) != width:
        raise ValueError('wrong embedding width')
    vec = tuple(number(x, 'coordinate', -1e6, 1e6) for x in raw)
    witnessed = record.get('witnessed', False)
    if type(witnessed) is not bool:
        raise ValueError('witnessed must be a boolean')
    return Feature(
        identifier(record.get('id'), 'clip id'),
        vec,
        number(record.get('quality', 1), 'quality', 0, 1e6),
        identifier(record.get('station', 'archive'), 'station'),
        witnessed,
    )


def physical(group, width):
    if not isinstance(group, dict):
        raise ValueError('microbatch must be an object')
    name = identifier(group.get('rank'), 'rank')
    rows = group.get('rows')
    mask = group.get('mask')
    if not isinstance(rows, list) or not isinstance(mask, str) or len(rows) != len(mask) or len(rows) > 8000:
        raise ValueError('mask and row count must match')
    if any(bit not in '01' for bit in mask):
        raise ValueError('mask must consist of zeroes and ones')
    features = [read_feature(raw, width) for raw, bit in zip(rows, mask) if bit == '1']
    return name, features, len(rows) - len(features)


def microbatches(rows, batch_size, pad=1):
    if type(batch_size) is not int or not 1 <= batch_size <= 8000 or not 1 <= pad <= 32:
        raise ValueError('invalid microbatch packing limits')
    for start in range(0, len(rows), batch_size):
        values = rows[start:start + batch_size]
        missing = (-len(values)) % pad
        yield {
            'rank': f'rank-{start // batch_size:04}',
            'rows': [feature.note() for feature in values] + [None] * missing,
            'mask': '1' * len(values) + '0' * missing,
        }
