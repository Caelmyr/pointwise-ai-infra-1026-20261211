from dataclasses import dataclass

from ..observations.contracts import number


@dataclass(frozen=True)
class Schedule:
    temperature: float
    gain: float
    floor: float

    @classmethod
    def read(cls, value):
        if value is None:
            value = {}
        if not isinstance(value, dict):
            raise ValueError('expected a loss schedule object')
        return cls(
            number(value.get('temperature', 1), 'temperature', 1e-8, 1e6),
            number(value.get('gain', 1), 'gain', -10, 10),
            number(value.get('quality_floor', 0), 'quality floor', 0, 1e6),
        )


@dataclass(frozen=True)
class Candidate:
    key: str
    score: float
    weight: float
    station: str
    witnessed: bool

    def document(self):
        return {
            'id': self.key,
            'score': self.score,
            'weight': self.weight,
            'witnessed': self.witnessed,
            'station': self.station,
        }
