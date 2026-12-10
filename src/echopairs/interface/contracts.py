import json
from urllib.parse import parse_qsl, urlsplit


def split_target(target):
    location = urlsplit(target)
    query = parse_qsl(location.query, max_num_fields=20, keep_blank_values=True)
    mapping = dict(query)
    if len(query) != len(mapping):
        raise ValueError('query has repeated fields')
    return location.path, mapping


def query_count(query, name, default):
    value = query.get(name)
    if value is None:
        return default
    if not value.isascii() or not value.isdigit() or len(value) > 10:
        raise ValueError('expected a decimal query count')
    return int(value)


def from_wire(buffer, length):
    size = int(length or 0)
    if not 0 < size < 30 * 1024 * 1024:
        raise ValueError('JSON request size is outside bounds')
    payload = buffer.read(size)
    if len(payload) != size:
        raise ValueError('truncated JSON request')
    return json.loads(payload)


def outbound(document):
    return json.dumps(document, allow_nan=False, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


def header_pairs(code, message, body):
    fields = {
        'Content-Type': 'application/json; charset=utf-8',
        'Content-Length': str(len(body)),
        'Cache-Control': 'no-store',
    }
    if code == 405:
        fields['Allow'] = ', '.join(message['allowed'])
    if code == 503:
        fields['Retry-After'] = '1'
    return fields.items()


def request_layout(body):
    return {
        'bytes': len(outbound(body)),
        'fields': sorted(body),
        'array_fields': [name for name in sorted(body) if isinstance(body[name], list)],
    }
