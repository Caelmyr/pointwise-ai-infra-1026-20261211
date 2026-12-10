"""Round-level sample-usage allocation for the Echopairs training desk.

A *round* is one authorized consumption context bound to a registered plan
preparation (plan name + content checksum).  Independently witnessed clips may
be routed to either the training entry or the independent witness entry, but
the same clip can only be registered to one route inside one round.
"""

from .contracts import RoundConflict, round_identifier
from .rule import POLICIES, build_allocation, delivery_fingerprint


__all__ = [
    'RoundConflict',
    'round_identifier',
    'POLICIES',
    'build_allocation',
    'delivery_fingerprint',
]
