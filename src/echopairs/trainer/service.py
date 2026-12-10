from collections import Counter

from ..objective.service import independent_witness, interpret
from ..observations.contracts import identifier, integer, number
from ..plans.service import compose, select
from .contracts import Delivery
from .storage import TrainingBook


class Trainer:
    def __init__(self, database):
        self.database = database
        self.book = TrainingBook(database)

    def register(self, payload):
        key = identifier(payload.get('name'), 'plan')
        scope = compose(payload)
        self.book.prepare(key, scope)
        return {'plan': key, 'checksum': scope.checksum, 'scope': scope.content()}

    def main(self, name):
        scope = self.book.plan(identifier(name, 'plan'))
        return {'plan': name, 'checksum': scope.checksum, 'scope': scope.content()}

    def execute(self, action, payload):
        name = identifier(payload.get('name'), 'plan')
        with self.database:
            self.database.execute('BEGIN IMMEDIATE')
            scope = self.book.plan(name)
            before = self.book.state(scope.cycle)
            actual = select(scope, payload.get('candidates'))
            schedule = dict(scope.schedule, gain=before.gain)
            if action == 'train':
                metrics = interpret(scope.positive, actual, schedule)
                if not metrics['negative_count']:
                    raise ValueError('training needs at least one eligible negative')
                rate = number(payload.get('rate', 0.1), 'rate', 0.0, 1.0)
                current = before.changed(metrics['gain_gradient'], rate)
            elif action == 'witness' and len(actual) == 1:
                metrics = independent_witness(scope.positive, actual[0], schedule)
                current = before
            else:
                raise ValueError('witness consumption requires exactly one candidate')
            used = tuple(metrics['keys']) if action == 'train' else tuple(row.key for row in actual)
            record = Delivery(name, action, used, before, current, metrics)
            return self.book.commit(record)

    def state(self, cycle):
        return self.book.state(identifier(cycle, 'cycle')).document()

    def history(self, cycle, limit=50):
        self.state(cycle)
        integer(limit, 'limit', 1, 1000)
        return self.book.history(cycle, limit)

    def activity_index(self, cycle, limit):
        activities = self.history(cycle, limit)
        channels = Counter(record['action'] for record in activities)
        usage = Counter((key, row['action']) for row in activities for key in row['used'])
        return {
            'actions': dict(sorted(channels.items())),
            'uses': [{'sample': sample, 'action': action, 'count': count}
                     for (sample, action), count in sorted(usage.items())],
        }

    def list(self, cycle):
        return self.book.listing(identifier(cycle, 'cycle'))

    def scoreboard(self, cycle, limit=50):
        steps = self.history(cycle, limit)
        training = [row for row in steps if row['action'] == 'train']
        witnessed = [row for row in steps if row['action'] == 'witness']
        measured = [row['metrics']['margin'] for row in witnessed]
        return {
            'current': self.state(cycle),
            'training_count': len(training),
            'witness_count': len(witnessed),
            'passing_witnesses': sum(row['metrics']['passes'] for row in witnessed),
            'training_gain_change': sum(row['current']['gain'] - row['before']['gain'] for row in training),
            'maximum_margin': max(measured, default=None),
            'minimum_margin': min(measured, default=None),
        }

    def histogram(self, cycle, limit):
        history = self.history(cycle, limit)
        counts = Counter(len(row['used']) for row in history if row['action'] == 'train')
        return [{'negative_count': size, 'batches': counts[size]} for size in sorted(counts)]

    def plan_events(self, name, limit):
        self.main(name)
        return self.book.plan_events(name, integer(limit, 'limit', 1, 100))

    def event(self, serial):
        return self.book.event(integer(serial, 'event', 1, 2**53))

    def compare_stages(self, first, second):
        a = self.event(first)
        b = self.event(second)
        if a['current']['cycle'] != b['current']['cycle']:
            raise ValueError('events belong to distinct cycles')
        return {
            'before': a,
            'after': b,
            'gain_delta': b['current']['gain'] - a['current']['gain'],
            'step_delta': b['current']['step'] - a['current']['step'],
            'overlap': sorted(set(a['used']) & set(b['used'])),
        }
