from dataclasses import dataclass
from hashlib import sha256
import json

from ..objective.contracts import Candidate


@dataclass(frozen=True)
class Scope:
    cycle: str
    anchor: str
    positive: Candidate
    candidates: tuple[Candidate, ...]
    rejected: dict
    cutoff: int
    schedule: dict

    def content(self):
        return {
            'cycle': self.cycle,
            'anchor': self.anchor,
            'positive': self.positive.document(),
            'candidate_pool': [entry.document() for entry in self.candidates],
            'excluded': self.rejected,
            'cutoff': self.cutoff,
            'schedule': self.schedule,
        }

    @property
    def checksum(self):
        wire = json.dumps(self.content(), sort_keys=True, allow_nan=False, separators=(',', ':'))
        return sha256(wire.encode('ascii')).hexdigest()


def read_candidate(raw):
    return Candidate(raw['id'], raw['score'], raw['weight'], raw['station'], raw['witnessed'])


def restore(content):
    return Scope(
        content['cycle'], content['anchor'], read_candidate(content['positive']),
        tuple(read_candidate(raw) for raw in content['candidate_pool']), content['excluded'],
        content['cutoff'], content['schedule'],
    )
