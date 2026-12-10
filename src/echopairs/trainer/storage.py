import json

from ..plans.contracts import restore
from .contracts import Tower

_SQL = '''
CREATE TABLE IF NOT EXISTS towers (cycle TEXT PRIMARY KEY, step INTEGER, gain REAL);
CREATE TABLE IF NOT EXISTS plans (name TEXT PRIMARY KEY, cycle TEXT, fingerprint TEXT, contents TEXT);
CREATE INDEX IF NOT EXISTS plans_by_cycle ON plans(cycle, name);
CREATE TABLE IF NOT EXISTS activity (serial INTEGER PRIMARY KEY, cycle TEXT, name TEXT, action TEXT, report TEXT);
CREATE INDEX IF NOT EXISTS activity_by_cycle ON activity(cycle, serial);
CREATE TABLE IF NOT EXISTS allocations (
    round_id TEXT PRIMARY KEY,
    cycle TEXT NOT NULL,
    name TEXT NOT NULL,
    checksum TEXT NOT NULL,
    policy TEXT NOT NULL,
    document TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS allocations_by_cycle ON allocations(cycle, round_id);
CREATE TABLE IF NOT EXISTS round_claims (
    round_id TEXT NOT NULL,
    sample TEXT NOT NULL,
    route TEXT NOT NULL CHECK(route IN ('train', 'witness')),
    serial INTEGER NOT NULL,
    PRIMARY KEY (round_id, sample)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS delivery_receipts (
    idempotency_key TEXT PRIMARY KEY,
    round_id TEXT,
    action TEXT NOT NULL,
    name TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    serial INTEGER NOT NULL,
    report TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS round_attempts (
    serial INTEGER PRIMARY KEY AUTOINCREMENT,
    round_id TEXT,
    action TEXT NOT NULL,
    samples TEXT NOT NULL,
    outcome TEXT NOT NULL,
    reason TEXT NOT NULL,
    request TEXT NOT NULL
);
'''


class TrainingBook:
    def __init__(self, database):
        self.database = database
        database.executescript(_SQL)

    def prepare(self, name, scope):
        report = json.dumps(scope.content(), sort_keys=True, allow_nan=False)
        with self.database:
            self.database.execute('INSERT OR IGNORE INTO towers VALUES (?, 0, 1.0)', (scope.cycle,))
            result = self.database.execute('INSERT OR IGNORE INTO plans VALUES (?, ?, ?, ?)', (name, scope.cycle, scope.checksum, report))
            if result.rowcount == 0 and self.plan(name).checksum != scope.checksum:
                raise ValueError('existing plan has different preparation evidence')

    def plan(self, name):
        record = self.database.execute('SELECT contents FROM plans WHERE name=?', (name,)).fetchone()
        if record is None:
            raise KeyError(name)
        return restore(json.loads(record[0]))

    def has_plan(self, name):
        return self.database.execute('SELECT 1 FROM plans WHERE name=?', (name,)).fetchone() is not None

    def state(self, cycle):
        result = self.database.execute('SELECT step, gain FROM towers WHERE cycle=?', (cycle,)).fetchone()
        if result is None:
            raise KeyError(cycle)
        return Tower(cycle, *result)

    def commit(self, delivery):
        with_update = delivery.current
        self.database.execute('UPDATE towers SET step=?, gain=? WHERE cycle=?',
                              (with_update.step, with_update.gain, with_update.cycle))
        report = delivery.document()
        cursor = self.database.execute(
            'INSERT INTO activity(cycle, name, action, report) VALUES (?, ?, ?, ?)',
            (with_update.cycle, delivery.plan, delivery.action, json.dumps(report, allow_nan=False)),
        )
        return report, cursor.lastrowid

    def history(self, cycle, limit):
        rows = self.database.execute('SELECT report FROM activity WHERE cycle=? ORDER BY serial DESC LIMIT ?', (cycle, limit))
        return [json.loads(item[0]) for item in rows]

    def listing(self, cycle):
        q = 'SELECT name, fingerprint FROM plans WHERE cycle=? ORDER BY name'
        return [{'plan': name, 'checksum': key} for name, key in self.database.execute(q, (cycle,))]

    def plan_events(self, name, limit):
        rows = self.database.execute(
            'SELECT serial, report FROM activity WHERE name=? ORDER BY serial DESC LIMIT ?',
            (name, limit),
        )
        return [{'serial': serial, 'event': json.loads(report)} for serial, report in rows]

    def event(self, serial):
        row = self.database.execute('SELECT report FROM activity WHERE serial=?', (serial,)).fetchone()
        if row is None:
            raise KeyError(serial)
        return json.loads(row[0])

    # -- round allocation ledger -------------------------------------------------

    def insert_allocation(self, round_id, cycle, name, checksum, policy, document):
        wire = json.dumps(document, sort_keys=True, allow_nan=False)
        self.database.execute(
            'INSERT INTO allocations(round_id, cycle, name, checksum, policy, document) '
            'VALUES (?, ?, ?, ?, ?, ?)',
            (round_id, cycle, name, checksum, policy, wire),
        )

    def allocation(self, round_id):
        row = self.database.execute(
            'SELECT round_id, cycle, name, checksum, policy, document '
            'FROM allocations WHERE round_id=?', (round_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            'round': row[0], 'cycle': row[1], 'name': row[2], 'checksum': row[3],
            'policy': row[4], 'document': json.loads(row[5]),
        }

    def allocations(self, cycle=None, name=None, limit=100):
        clauses, params = [], []
        if cycle:
            clauses.append('cycle=?')
            params.append(cycle)
        if name:
            clauses.append('name=?')
            params.append(name)
        where = ('WHERE ' + ' AND '.join(clauses)) if clauses else ''
        params.append(limit)
        rows = self.database.execute(
            f'SELECT round_id, cycle, name, checksum, policy FROM allocations '
            f'{where} ORDER BY round_id LIMIT ?', params,
        ).fetchall()
        return [
            {'round': r[0], 'cycle': r[1], 'plan': r[2], 'checksum': r[3], 'policy': r[4]}
            for r in rows
        ]

    def insert_claim(self, round_id, sample, route, serial):
        self.database.execute(
            'INSERT INTO round_claims(round_id, sample, route, serial) VALUES (?, ?, ?, ?)',
            (round_id, sample, route, serial),
        )

    def claims(self, round_id):
        rows = self.database.execute(
            'SELECT sample, route, serial FROM round_claims WHERE round_id=? ORDER BY sample',
            (round_id,),
        ).fetchall()
        return [{'sample': s, 'route': route, 'serial': serial} for s, route, serial in rows]

    def claim(self, round_id, sample):
        row = self.database.execute(
            'SELECT route, serial FROM round_claims WHERE round_id=? AND sample=?',
            (round_id, sample),
        ).fetchone()
        return None if row is None else {'route': row[0], 'serial': row[1]}

    def add_delivery_receipt(self, key, round_id, action, name, fingerprint, serial, report):
        self.database.execute(
            'INSERT INTO delivery_receipts(idempotency_key, round_id, action, name, '
            'fingerprint, serial, report) VALUES (?, ?, ?, ?, ?, ?, ?)',
            (key, round_id, action, name, fingerprint, serial, json.dumps(report, allow_nan=False)),
        )

    def delivery_receipt(self, key):
        row = self.database.execute(
            'SELECT round_id, action, name, fingerprint, serial, report '
            'FROM delivery_receipts WHERE idempotency_key=?', (key,),
        ).fetchone()
        if row is None:
            return None
        return {
            'round': row[0], 'action': row[1], 'name': row[2], 'fingerprint': row[3],
            'serial': row[4], 'report': json.loads(row[5]),
        }

    def record_attempt(self, round_id, action, samples, outcome, reason, request):
        with self.database:
            self.database.execute(
                'INSERT INTO round_attempts(round_id, action, samples, outcome, reason, request) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (round_id, action, json.dumps(list(samples), allow_nan=False), outcome, reason,
                 json.dumps(request, sort_keys=True, allow_nan=False, default=str)),
            )

    def attempts(self, round_id):
        rows = self.database.execute(
            'SELECT serial, round_id, action, samples, outcome, reason FROM round_attempts '
            'WHERE round_id=? ORDER BY serial', (round_id,),
        ).fetchall()
        return [
            {'serial': serial, 'round': rid, 'action': action,
             'samples': json.loads(samples), 'outcome': outcome, 'reason': reason}
            for serial, rid, action, samples, outcome, reason in rows
        ]
