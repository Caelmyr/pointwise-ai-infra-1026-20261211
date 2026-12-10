from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Feature:
    key: str
    vec: tuple[float, ...]
    quality: float
    station: str
    witnessed: bool

    def note(self):
        return {
            'id': self.key,
            'vector': list(self.vec),
            'quality': self.quality,
            'station': self.station,
            'witnessed': self.witnessed,
        }


def identifier(value, kind):
    if not isinstance(value, str) or not 1 <= len(value) <= 80:
        raise ValueError(f'{kind} must identify a field record')
    if any(not (char.isascii() and (char.isalnum() or char in '-_.')) for char in value):
        raise ValueError(f'{kind} contains unsupported characters')
    return value


def integer(value, topic, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f'{topic} must be an integer from {lower} to {upper}')
    return value


def number(value, topic, lower, upper):
    if type(value) not in (int, float) or not lower <= value <= upper or not isfinite(value):
        raise ValueError(f'{topic} must be finite and between {lower} and {upper}')
    return float(value)
