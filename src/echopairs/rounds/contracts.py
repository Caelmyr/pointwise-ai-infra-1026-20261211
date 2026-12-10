from ..observations.contracts import identifier


class RoundConflict(Exception):
    """A round authorization cannot be satisfied as requested.

    Raised when a request would violate the per-round sample-usage allocation
    or replay an idempotency key with different content.  The interface layer
    maps this to HTTP 409; the failed command never reaches the event feed.
    """


def round_identifier(value):
    return identifier(value, 'round')
