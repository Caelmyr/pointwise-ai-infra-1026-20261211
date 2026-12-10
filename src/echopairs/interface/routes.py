from contextlib import closing
import sqlite3

from ..field.service import audit, capture_quality, compare_captures, compare_numeric_after_repack, provenance, relation_history
from ..observations.service import profile
from ..plans.service import candidate_effects, compare_subsets, dry_run_payload, evaluate_curve, prepare, schedules, score_margins, timeline
from ..rounds.contracts import RoundConflict
from ..trainer.service import Trainer
from .contracts import query_count, request_layout, split_target


class Terminal:
    def __init__(self, journal):
        self.journal = journal

    def request(self, method, target, body):
        try:
            endpoint, query = split_target(target)
            if not isinstance(body, dict):
                raise ValueError('request requires a JSON object')
            with closing(sqlite3.connect(self.journal, timeout=3)) as connection:
                connection.execute('PRAGMA journal_mode=WAL')
                return dispatch(method, endpoint, query, body, Trainer(connection))
        except RoundConflict as exc:
            return 409, {'status': 'conflict', 'detail': str(exc)}
        except ValueError as exc:
            return 400, {'status': 'invalid', 'detail': str(exc)}
        except KeyError as exc:
            return 404, {'status': 'unknown', 'key': str(exc.args[0])}
        except sqlite3.OperationalError as exc:
            if 'locked' not in str(exc).lower():
                raise
            return 503, {'status': 'journal-busy'}


def dispatch(method, endpoint, query, body, trainer):
    cycle = query.get('cycle')
    operations = {
        'GET /healthz': lambda: {'status': 'ok'},
        'GET /routes': lambda: sorted(operations),
        'GET /model': lambda: trainer.state(cycle),
        'GET /events': lambda: trainer.history(cycle, query_count(query, 'limit', 50)),
        'GET /usage': lambda: trainer.activity_index(cycle, query_count(query, 'limit', 100)),
        'GET /plan': lambda: trainer.main(query.get('name')),
        'GET /plans': lambda: trainer.list(cycle),
        'POST /plan': lambda: trainer.register(body),
        'POST /allocation': lambda: trainer.allocate(body),
        'GET /allocation': lambda: trainer.allocation_view(query.get('name'), query.get('round')),
        'GET /rounds': lambda: trainer.rounds(cycle, query_count(query, 'limit', 100)),
        'POST /training': lambda: trainer.execute('train', body),
        'POST /witness': lambda: trainer.execute('witness', body),
        'POST /preview': lambda: prepare(body),
        'POST /capture': lambda: profile(body),
        'POST /audit': lambda: audit(body),
        'POST /compare': lambda: compare_captures(body),
        'POST /schedules': lambda: schedules(body),
        'POST /provenance': lambda: provenance(body),
        'POST /marginals': lambda: candidate_effects(body),
        'POST /subsets': lambda: compare_subsets(body),
        'POST /gain-curve': lambda: evaluate_curve(body),
        'POST /layout': lambda: request_layout(body),
        'GET /scoreboard': lambda: trainer.scoreboard(cycle, query_count(query, 'limit', 50)),
        'GET /histogram': lambda: trainer.histogram(cycle, query_count(query, 'limit', 50)),
        'POST /margins': lambda: score_margins(body),
        'POST /dry-run': lambda: dry_run_payload(body),
        'POST /capture-quality': lambda: capture_quality(body),
        'POST /repack': lambda: compare_numeric_after_repack(body),
        'GET /plan-events': lambda: trainer.plan_events(query.get('name'), query_count(query, 'limit', 50)),
        'GET /event': lambda: trainer.event(query_count(query, 'serial', None)),
        'GET /events/compare': lambda: trainer.compare_stages(
            query_count(query, 'first', None),
            query_count(query, 'second', None),
        ),
        "POST /relation-history": lambda: relation_history(body),
        'POST /timeline': lambda: timeline(body),
    }
    key = f'{method} {endpoint}'
    call = operations.get(key)
    if call is None:
        allowed = sorted(name.split(' ', 1)[0] for name in operations if name.endswith(' ' + endpoint))
        return (405, {'status': 'wrong-method', 'allowed': allowed}) if allowed else (404, {'status': 'route-missing'})
    return 200, call()
