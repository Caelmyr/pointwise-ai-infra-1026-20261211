from dataclasses import dataclass


@dataclass(frozen=True)
class Tower:
    cycle: str
    step: int
    gain: float

    def changed(self, gradient, rate):
        gain = max(-10.0, min(10.0, self.gain - rate * gradient))
        return Tower(self.cycle, self.step + 1, gain)

    def document(self):
        return {'cycle': self.cycle, 'step': self.step, 'gain': self.gain}


@dataclass(frozen=True)
class Delivery:
    plan: str
    action: str
    used: tuple[str, ...]
    before: Tower
    current: Tower
    metrics: dict
    round_id: str | None = None

    def document(self):
        return {
            'plan': self.plan,
            'action': self.action,
            'round': self.round_id,
            'used': list(self.used),
            'before': self.before.document(),
            'current': self.current.document(),
            'metrics': self.metrics,
        }
