import json

from ..plans.contracts import restore
from .contracts import Tower

_SQL = '''
CREATE TABLE IF NOT EXISTS towers (cycle TEXT PRIMARY KEY, step INTEGER, gain REAL);
CREATE TABLE IF NOT EXISTS plans (name TEXT PRIMARY KEY, cycle TEXT, fingerprint TEXT, contents TEXT);
CREATE INDEX IF NOT EXISTS plans_by_cycle ON plans(cycle, name);
CREATE TABLE IF NOT EXISTS activity (serial INTEGER PRIMARY KEY, cycle TEXT, name TEXT, action TEXT, report TEXT);
CREATE INDEX IF NOT EXISTS activity_by_cycle ON activity(cycle, serial);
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
        self.database.execute('INSERT INTO activity(cycle, name, action, report) VALUES (?, ?, ?, ?)',
                              (with_update.cycle, delivery.plan, delivery.action, json.dumps(report, allow_nan=False)))
        return report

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
