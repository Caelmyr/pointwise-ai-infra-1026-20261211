from collections import Counter

from ..objective.service import independent_witness, interpret
from ..observations.contracts import identifier, integer, number
from ..plans.service import compose, select
from ..rounds.contracts import RoundConflict, round_identifier
from ..rounds.rule import (
    POLICIES,
    WITNESS_FIRST,
    assert_route_allowed,
    build_allocation,
    delivery_fingerprint,
)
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

    # -- round allocation -------------------------------------------------------

    def allocate(self, payload):
        name = identifier(payload.get('name'), 'plan')
        policy = payload.get('policy', WITNESS_FIRST)
        if not isinstance(policy, str) or policy not in POLICIES:
            raise ValueError(f'policy must be one of {", ".join(POLICIES)}')
        round_id = payload.get('round') or name
        round_id = round_identifier(round_id)
        # Convenience for a direct plan document: register it through the same
        # checksum-protected preparation path as POST /plan.  The allocation
        # below still binds to the stored evidence, never to re-read labels.
        if not self.book.has_plan(name) and isinstance(payload.get('observations'), dict):
            self.register(payload)
        with self.database:
            self.database.execute('BEGIN IMMEDIATE')
            scope = self.book.plan(name)
            existing = self.book.allocation(round_id)
            if existing is not None:
                if (existing['name'], existing['checksum'], existing['policy']) != (
                    name, scope.checksum, policy,
                ):
                    raise RoundConflict(
                        f'round {round_id} is already allocated under a different plan '
                        'evidence or policy; the original authorization cannot be replaced',
                    )
                return existing['document']
            model = self.book.state(scope.cycle).document()
            document = build_allocation(scope, round_id, name, policy, model)
            self.book.insert_allocation(
                round_id, scope.cycle, name, scope.checksum, policy, document,
            )
            return document

    def allocation_view(self, name=None, round_id=None):
        if round_id is None:
            if name is None:
                raise ValueError('allocation query requires round or name')
            round_id = identifier(name, 'plan')
        else:
            round_id = round_identifier(round_id)
        row = self.book.allocation(round_id)
        if row is None:
            raise KeyError(round_id)
        document = dict(row['document'])
        document['state'] = self._round_state(row)
        return document

    def rounds(self, cycle=None, limit=100):
        if cycle is not None and cycle != '':
            cycle = identifier(cycle, 'cycle')
        else:
            cycle = None
        integer(limit, 'limit', 1, 500)
        rows = self.book.allocations(cycle=cycle, limit=limit)
        for row in rows:
            claims = self.book.claims(row['round'])
            row['claim_count'] = len(claims)
            row['claims'] = claims
        return rows

    def _round_state(self, row):
        round_id = row['round']
        name = row['name']
        claims = self.book.claims(round_id)
        attempts = self.book.attempts(round_id)
        events = [
            entry for entry in self.book.plan_events(name, 1000)
            if entry['event'].get('round') == round_id
        ]
        route_state = {}
        for route in ('train', 'witness'):
            route_events = [entry for entry in events if entry['event']['action'] == route]
            used = sorted({
                sample for entry in route_events for sample in entry['event']['used']
            })
            if route == 'train':
                impact = {
                    'deliveries': len(route_events),
                    'steps_advanced': sum(
                        entry['event']['current']['step'] - entry['event']['before']['step']
                        for entry in route_events
                    ),
                    'gain_delta': sum(
                        entry['event']['current']['gain'] - entry['event']['before']['gain']
                        for entry in route_events
                    ),
                    'used_samples': used,
                }
            else:
                margins = [
                    entry['event']['metrics'].get('margin') for entry in route_events
                    if entry['event'].get('metrics')
                ]
                impact = {
                    'signings': len(route_events),
                    'margins': margins,
                    'passing_witnesses': sum(
                        bool(entry['event']['metrics'].get('passes')) for entry in route_events
                    ),
                    'used_samples': used,
                }
            declared = row['document']['routes'].get(
                'training' if route == 'train' else 'witness', {},
            )
            if route_events:
                status = 'recorded'
            elif declared.get('status') == 'unavailable':
                status = 'unavailable'
            else:
                status = 'ready'
            route_state[route] = {
                'status': status,
                'declared_samples': declared.get('samples', []),
                'event_serials': [entry['serial'] for entry in route_events],
                'impact': impact,
                'prerequisite_checks': declared.get('checks', []),
                'planned_metrics': declared.get('planned_metrics'),
                'unavailable_reason': declared.get('unavailable_reason'),
            }
        return {
            'claims': claims,
            'attempts': attempts,
            'events': [
                {
                    'serial': entry['serial'],
                    'action': entry['event']['action'],
                    'used': entry['event']['used'],
                    'before': entry['event']['before'],
                    'current': entry['event']['current'],
                    'metrics': entry['event']['metrics'],
                }
                for entry in events
            ],
            'routes': route_state,
        }

    # -- delivery entries -------------------------------------------------------

    def execute(self, action, payload):
        name = identifier(payload.get('name'), 'plan')
        round_id = payload.get('round')
        if round_id is not None:
            round_id = round_identifier(round_id)
        key = payload.get('idempotency_key')
        if key is not None and (not isinstance(key, str) or not 1 <= len(key) <= 128):
            raise ValueError('idempotency_key must be a string of 1 to 128 characters')
        try:
            with self.database:
                self.database.execute('BEGIN IMMEDIATE')
                return self._deliver(action, payload, name, round_id, key)
        except RoundConflict as exc:
            self._record_denied_attempt(action, round_id, payload, exc)
            raise

    def _record_denied_attempt(self, action, round_id, payload, exc):
        samples = payload.get('candidates')
        sample_ids = [str(item) for item in samples] if isinstance(samples, list) else []
        try:
            self.book.record_attempt(
                round_id or '', action, sample_ids, 'denied', str(exc), payload,
            )
        except Exception:  # audit bookkeeping must never mask the authorization conflict
            pass

    def _deliver(self, action, payload, name, round_id, key):
        scope = self.book.plan(name)
        fingerprint = delivery_fingerprint(action, name, round_id, payload)

        # Lost-reply replay: the same idempotency key returns the original
        # confirmation and never touches the tower or the event feed again.
        if key is not None:
            receipt = self.book.delivery_receipt(key)
            if receipt is not None:
                if receipt['fingerprint'] != fingerprint:
                    raise RoundConflict(
                        f'idempotency key {key!r} was already used for a different request',
                    )
                replay = dict(receipt['report'])
                replay['replayed'] = True
                replay['delivery_serial'] = receipt['serial']
                return replay

        allocation_row = self.book.allocation(round_id) if round_id is not None else None
        if round_id is not None and allocation_row is None:
            raise KeyError(round_id)
        allocation = allocation_row['document'] if allocation_row is not None else None
        if allocation is not None and allocation['checksum'] != scope.checksum:
            raise RoundConflict(
                'round allocation is bound to preparation evidence that differs from the registered plan',
            )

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

        if allocation is not None:
            existing_claims = {
                claim['sample']: {'route': claim['route'], 'serial': claim['serial']}
                for claim in self.book.claims(round_id)
            }
            assert_route_allowed(allocation, action, used, existing_claims)

        record = Delivery(name, action, used, before, current, metrics, round_id=round_id)
        report, serial = self.book.commit(record)

        if allocation is not None:
            witnessed_ids = {sample['id'] for sample in allocation['samples'] if sample['witnessed']}
            for sample_id in used:
                if sample_id in witnessed_ids:
                    self.book.insert_claim(round_id, sample_id, action, serial)

        if key is not None:
            self.book.add_delivery_receipt(
                key, round_id, action, name, fingerprint, serial, report,
            )
        return report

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
