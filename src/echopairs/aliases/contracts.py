from dataclasses import dataclass

from ..observations.contracts import identifier, integer


@dataclass(frozen=True)
class Link:
    left: str
    right: str
    observed: int
    approved: bool
    reviewer: str

    @classmethod
    def read(cls, note):
        if not isinstance(note, dict):
            raise ValueError('alias evidence must be an object')
        left, right = sorted((identifier(note.get('a'), 'clip'), identifier(note.get('b'), 'clip')))
        observed = integer(note.get('observed'), 'observed', 0, 2**53)
        approval = note.get('approved')
        if type(approval) is not bool or left == right:
            raise ValueError('alias evidence must connect distinct clips with an approval flag')
        return cls(left, right, observed, approval, identifier(note.get('reviewer'), 'reviewer'))

    def document(self):
        return {'a': self.left, 'b': self.right, 'observed': self.observed, 'approved': self.approved, 'reviewer': self.reviewer}
