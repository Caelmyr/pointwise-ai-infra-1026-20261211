#!/usr/bin/env python3
"""Acceptance driver for the Echopairs preparation -> allocation -> delivery chain.

Run from the repository root (or anywhere):

    python3 scripts/accept_chain.py

It verifies, with real fixture files and a real SQLite journal:

  1. relay-plan.json and split-plan.json prepare identical candidates and loss
     item-by-item, under rank microbatch masks, reordered ranks and dirty
     masked padding;
  2. early-link.json is distinguished because its approval tick (observed=5)
     is outside the inclusive cutoff (4);
  3. the single independently witnessed sample (ridge-hard) is allocated to
     independent review (witness-first): training consumes the ordinary valid
     negative marina-easy via fixtures/harbor-train.json and advances the
     model once; the witness entry signs ridge-hard via
     fixtures/ridge-witness.json;
  4. a fresh CLI process ("restart") re-sends the original training request
     with its delivery key and only reads back the original confirmation;
  5. the other entry tries to claim the occupied witness sample and is
     rejected; model, claims and history show no duplication or cross-use;
  6. the training-first policy and the extra-witness ordinary case are
     exercised as additional rule scenes.

The process exits non-zero if any acceptance check fails.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from echopairs.aliases.service import resolve  # noqa: E402
from echopairs.interface.routes import Terminal  # noqa: E402
from echopairs.observations.service import read_batch  # noqa: E402
from echopairs.plans.service import prepare  # noqa: E402

FIXTURES = ROOT / 'fixtures'
RUN_DIR = Path(os.environ.get('ECHOPAIRS_ACCEPT_DIR', '/tmp/echopairs-chain-run'))

CHECKS = []


def check(name, condition, detail=''):
    CHECKS.append((name, bool(condition), detail))
    mark = 'PASS' if condition else 'FAIL'
    print(f'  [{mark}] {name}' + (f' -- {detail}' if detail else ''))
    return condition


def load_fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding='utf-8'))


def write_request(filename, body):
    path = RUN_DIR / filename
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding='utf-8')
    return path


def cli(journal, method, target, body_path=None):
    """Invoke the shipped CLI exactly like the README documents it."""
    command = [sys.executable, '-m', 'echopairs', '--journal', str(journal),
               'request', method, target]
    if body_path is not None:
        command.append(str(body_path))
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONHASHSEED='0')
    proc = subprocess.run(command, cwd=str(ROOT), env=env, text=True,
                          capture_output=True, timeout=120)
    try:
        data = json.loads(proc.stdout) if proc.stdout.strip() else None
    except json.JSONDecodeError:
        data = None
    return proc.returncode, data, proc.stderr.strip()


def section(title):
    print('\n' + '=' * 78)
    print(title)
    print('=' * 78)


def itemized(plan_name):
    plan = load_fixture(plan_name)
    out = prepare(plan)
    print(f'  {plan_name}: checksum={out["checksum"][:16]}... loss={out["diagnostics"]["loss"]:.12f}')
    for candidate in out['scope']['candidate_pool']:
        print(f'    participate  {candidate["id"]:<16} score={candidate["score"]:>4} '
              f'weight={candidate["weight"]:g} witnessed={str(candidate["witnessed"]):<5} '
              f'station={candidate["station"]}')
    for reason, ids in sorted(out['scope']['excluded'].items()):
        for clip_id in ids:
            why = {
                'positive_alias': 'already in the positive equivalence family via approved in-window link',
                'zero_quality': 'non-positive quality weight',
                'duplicate_family': 'weaker duplicate of an already selected family member',
            }.get(reason, reason)
            print(f'    excluded     {clip_id:<16} reason={reason} ({why})')
    _, rows, metrics = read_batch(plan['observations'])
    evidence = resolve(rows, plan.get('links', []), plan['cutoff'])
    if evidence['ignored']:
        print(f'    evidence ignored: {evidence["ignored"]}')
    print(f'    mask padding: {metrics["padding_by_rank"]}')
    return out


def scene_parity():
    section('SCENE 1  Fixture parity: item-by-item, batching, order, dirty padding')
    relay = itemized('relay-plan.json')
    split = itemized('split-plan.json')
    check('relay and split share content checksum', relay['checksum'] == split['checksum'],
          relay['checksum'][:16])
    check('relay and split share scope document', relay['scope'] == split['scope'])
    check('relay and split share loss/gradient', relay['diagnostics'] == split['diagnostics'],
          f"loss={relay['diagnostics']['loss']:.12f}")
    check('compliant candidates are ridge-hard then marina-easy',
          [c['id'] for c in relay['scope']['candidate_pool']] == ['ridge-hard', 'marina-easy'])
    check('interval-alias removed as positive-family member',
          relay['scope']['excluded'].get('positive_alias') == ['interval-alias'])

    poisoned = json.loads(json.dumps(load_fixture('relay-plan.json')))
    poisoned['observations']['samples'].reverse()
    for block in poisoned['observations']['samples']:
        for index, bit in enumerate(block['mask']):
            if bit == '0':
                block['rows'][index] = {'id': 'poison-padding', 'vector': ['bogus', 'x']}
    poisoned_out = prepare(poisoned)
    check('reordered ranks + poisoned zero-mask padding keep same preparation',
          poisoned_out == relay, f"checksum={poisoned_out['checksum'][:16]}")

    split_poisoned = json.loads(json.dumps(load_fixture('split-plan.json')))
    for block in split_poisoned['observations']['samples']:
        for index, bit in enumerate(block['mask']):
            if bit == '0':
                block['rows'][index] = None
    check('split microbatch repacking with null padding matches relay',
          prepare(split_poisoned)['checksum'] == relay['checksum'])


def scene_early_link():
    section('SCENE 2  early-link.json: same acoustics, approval outside the cutoff')
    relay = prepare(load_fixture('relay-plan.json'))
    early = itemized('early-link.json')
    check('early-link preview checksum differs', early['checksum'] != relay['checksum'])
    ids = [c['id'] for c in early['scope']['candidate_pool']]
    check('future alias is not merged: interval-alias leads the pool at score 4',
          ids == ['interval-alias', 'ridge-hard', 'marina-easy'], str(ids))
    check('future evidence raises the loss',
          early['diagnostics']['loss'] > 2 and relay['diagnostics']['loss'] < 0.4,
          f"early loss={early['diagnostics']['loss']:.6f} relay loss={relay['diagnostics']['loss']:.6f}")
    plan = load_fixture('early-link.json')
    _, rows, _ = read_batch(plan['observations'])
    evidence = resolve(rows, plan['links'], plan['cutoff'])
    check('link observed=5 with cutoff=4 is ignored as later evidence',
          evidence['ignored'] == {'later': 1} and evidence['eligible_links'] == [],
          json.dumps(evidence['ignored']))


def scene_live_round():
    section('SCENE 3  Live single-witness round via real CLI entries + restart replay')
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    RUN_DIR.mkdir(parents=True)
    journal = RUN_DIR / 'chain.db'

    # The plan itself is registered straight from the provided fixture.
    rc, data, err = cli(journal, 'POST', '/plan', FIXTURES / 'relay-plan.json')
    check('POST /plan fixtures/relay-plan.json -> 200', rc == 0 and data and data.get('checksum'),
          err or (data or {}).get('checksum', '')[:16])
    check('registered checksum matches preview',
          data and data['checksum'] == prepare(load_fixture('relay-plan.json'))['checksum'])

    allocation_body = write_request('allocation-witness-first.json', {
        'name': 'relay-cohort', 'policy': 'witness-first',
    })
    rc, alloc, err = cli(journal, 'POST', '/allocation', allocation_body)
    check('POST /allocation witness-first -> 200', rc == 0 and alloc and alloc.get('round'), err)
    if alloc:
        print(f"  allocation round={alloc['round']} policy={alloc['policy']} checksum={alloc['checksum'][:16]}")
        print(f"  assignments: {json.dumps(alloc['assignments'], sort_keys=True)}")
        print(f"  planned training(marina): {alloc['routes']['training']['planned_metrics']}")
        print(f"  planned witness(ridge):   {alloc['routes']['witness']['planned_metrics']}")
        check('allocation sends ridge-hard to witness',
              alloc['assignments'].get('ridge-hard') == 'witness')
        check('allocation sends marina-easy to training',
              alloc['assignments'].get('marina-easy') == 'train')

    # Original training request: the provided harbor-train.json (marina) plus
    # the round binding and a durable delivery key.
    train_body = dict(load_fixture('harbor-train.json'),
                      round='relay-cohort', idempotency_key='accept-train-marina-0001')
    train_path = write_request('train-original.json', train_body)
    rc, trained, err = cli(journal, 'POST', '/training', train_path)
    check('POST /training harbor-train-derived (marina) -> 200',
          rc == 0 and trained and trained.get('current', {}).get('step') == 1, err)
    if trained:
        print(f"  TRAIN receipt serial-less doc: used={trained['used']} "
              f"before={trained['before']} current={trained['current']}")
        print(f"    loss={trained['metrics']['loss']:.12f} "
              f"gradient={trained['metrics']['gain_gradient']:.12f} "
              f"p_positive={trained['metrics']['probability']:.12f}")
        check('training used only the ordinary marina-easy negative',
              trained['used'] == ['marina-easy'])
        check('model advanced exactly one step with the stable gain rule',
              trained['current']['step'] == 1 and trained['before']['step'] == 0
              and abs(trained['current']['gain'] - 1.0071944839848366) < 1e-12)

    # Independent witness request: the provided ridge-witness.json (ridge).
    witness_body = dict(load_fixture('ridge-witness.json'),
                        round='relay-cohort', idempotency_key='accept-witness-ridge-0001')
    witness_path = write_request('witness-ridge.json', witness_body)
    rc, seen, err = cli(journal, 'POST', '/witness', witness_path)
    check('POST /witness ridge-witness-derived (ridge-hard) -> 200',
          rc == 0 and seen and seen.get('metrics', {}).get('passes') is True, err)
    if seen and trained:
        print(f"  WITNESS receipt: used={seen['used']} margin={seen['metrics']['margin']:.12f} "
              f"log_loss={seen['metrics']['log_loss']:.12f} passes={seen['metrics']['passes']}")
        print(f"    model unchanged by witness: current={seen['current']}")
        check('witness margin equals the post-training calibration gain',
              abs(seen['metrics']['margin'] - trained['current']['gain']) < 1e-12)
        check('witness does not advance steps or gain',
              seen['current'] == trained['current'])

    rc, model_before_restart, _ = cli(journal, 'GET', '/model?cycle=harbor-language')
    check('GET /model before restart shows step 1',
          model_before_restart and model_before_restart['step'] == 1)

    # ---- Restart: a brand-new CLI process re-sends the original training ----
    print('\n  -- restart: new process re-sends the original training file --')
    rc, replay, err = cli(journal, 'POST', '/training', train_path)
    check('restart replay exits 0', rc == 0, err)
    check('replay reads back the original confirmation',
          replay and replay.get('replayed') is True and replay.get('delivery_serial') == 1
          and {k: v for k, v in replay.items() if k not in ('replayed', 'delivery_serial')} == trained,
          json.dumps(replay, sort_keys=True)[:300] if replay else 'no response')
    rc, model_after_replay, _ = cli(journal, 'GET', '/model?cycle=harbor-language')
    check('model gain/step did not advance on replay',
          model_after_replay == trained['current'], str(model_after_replay))

    rc, events, _ = cli(journal, 'GET', '/events?cycle=harbor-language&limit=50')
    check('event feed still holds exactly the original two deliveries',
          isinstance(events, list) and len(events) == 2
          and [e['action'] for e in events] == ['witness', 'train'],
          str([(e['action'], e['used']) for e in events if isinstance(e, dict)]))

    # ---- The other entry tries to claim the occupied witness sample -------
    print('\n  -- cross-entry claim: POST /training with ridge-hard --')
    cross_path = write_request('claim-ridge-from-training.json', {
        'name': 'relay-cohort', 'round': 'relay-cohort',
        'idempotency_key': 'accept-cross-train-ridge-0001', 'candidates': ['ridge-hard'],
    })
    rc, denied, err = cli(journal, 'POST', '/training', cross_path)
    check('cross-entry training claim is rejected with 409/exit 1',
          rc == 1 and denied and denied.get('status') == 'conflict'
          and 'allocated to the witness route' in denied.get('detail', ''),
          json.dumps(denied, ensure_ascii=False))
    print(f"    denial: {denied and denied.get('detail')}")

    repeat_witness_path = write_request('repeat-witness-ridge.json', dict(
        witness_body, idempotency_key='accept-witness-ridge-0002'))
    rc, denied_w, _ = cli(journal, 'POST', '/witness', repeat_witness_path)
    check('duplicate witness claim is rejected with 409',
          rc == 1 and denied_w and denied_w.get('status') == 'conflict'
          and 'already registered' in denied_w.get('detail', ''),
          json.dumps(denied_w, ensure_ascii=False))

    rc, model_final, _ = cli(journal, 'GET', '/model?cycle=harbor-language')
    check('model unchanged after denied cross-use attempts',
          model_final == trained['current'], str(model_final))
    rc, events_final, _ = cli(journal, 'GET', '/events?cycle=harbor-language&limit=50')
    check('no duplicate or cross-use event entered the history',
          isinstance(events_final, list) and len(events_final) == 2)
    rc, view, _ = cli(journal, 'GET', '/allocation?round=relay-cohort')
    if view:
        state = view['state']
        print(f"  claims: {json.dumps(state['claims'], sort_keys=True)}")
        print(f"  recorded routes: "
              f"train={state['routes']['train']['status']} serials={state['routes']['train']['event_serials']} "
              f"witness={state['routes']['witness']['status']} serials={state['routes']['witness']['event_serials']}")
        print(f"  denied attempts: {len(state['attempts'])}")
        for attempt in state['attempts']:
            print(f"    #{attempt['serial']} {attempt['action']} {attempt['samples']} -> {attempt['outcome']}: {attempt['reason']}")
        check('claim ledger has ridge-hard only under witness',
              state['claims'] == [{'sample': 'ridge-hard', 'route': 'witness', 'serial': 2}])
        check('both route states are recorded with the right impacts',
              state['routes']['train']['status'] == 'recorded'
              and state['routes']['witness']['status'] == 'recorded'
              and state['routes']['train']['impact']['used_samples'] == ['marina-easy']
              and state['routes']['witness']['impact']['used_samples'] == ['ridge-hard'])
        check('both denial attempts are queryable',
              [(a['action'], a['outcome']) for a in state['attempts']]
              == [('train', 'denied'), ('witness', 'denied')])
    rc, usage, _ = cli(journal, 'GET', '/usage?cycle=harbor-language')
    if usage:
        check('usage index counts each sample exactly once per route',
              usage['actions'] == {'train': 1, 'witness': 1}
              and {(u['sample'], u['action']): u['count'] for u in usage['uses']}
              .get(('ridge-hard', 'witness')) == 1,
              json.dumps(usage, sort_keys=True))
    return journal


def scene_training_first():
    section('SCENE 4  Training-first policy: hard witness updates training; review is starved')
    with tempfile.TemporaryDirectory(dir=RUN_DIR) as work:
        desk = Terminal(Path(work) / 'hard.db')
        code, plan = desk.request('POST', '/plan', load_fixture('relay-plan.json'))
        assert code == 200, plan
        code, alloc = desk.request('POST', '/allocation', {
            'name': 'relay-cohort', 'round': 'training-first', 'policy': 'training-first',
        })
        assert code == 200, alloc
        print(f"  assignments: {json.dumps(alloc['assignments'], sort_keys=True)}")
        check('training-first assigns ridge-hard to train',
              alloc['assignments']['ridge-hard'] == 'train')
        check('witness route has no sample and reports why',
              alloc['routes']['witness']['samples'] == []
              and alloc['routes']['witness']['status'] == 'unavailable'
              and 'assigned to training' in alloc['routes']['witness']['unavailable_reason'])
        train_body = dict(load_fixture('ridge-witness.json'), round='training-first',
                          idempotency_key='hard-train-1')
        code, trained = desk.request('POST', '/training', train_body)
        check('training consumes ridge-hard and advances gain',
              code == 200 and trained['used'] == ['ridge-hard']
              and abs(trained['current']['gain'] - 1.0268941421369995) < 1e-12,
              json.dumps(trained.get('current'), sort_keys=True))
        code, denied = desk.request('POST', '/witness', {
            'name': 'relay-cohort', 'round': 'training-first',
            'idempotency_key': 'hard-witness-cross', 'candidates': ['ridge-hard'],
        })
        check('witness entry rejected for training-registered sample (409)',
              code == 409 and 'allocated to the train route' in denied['detail'], denied['detail'])
        restarted = Terminal(Path(work) / 'hard.db')
        code, replay = restarted.request('POST', '/training', train_body)
        check('restart replay of hard training returns original receipt',
              code == 200 and replay.get('replayed') and replay['current'] == trained['current'])
        code, events = restarted.request('GET', '/events?cycle=harbor-language', {})
        check('hard round history has exactly one training event', len(events) == 1)


def scene_multi_witness():
    section('SCENE 5  Ordinary case: extra qualified witness -> distinct samples per route')
    with tempfile.TemporaryDirectory(dir=RUN_DIR) as work:
        desk = Terminal(Path(work) / 'multi.db')
        code, plan = desk.request('POST', '/plan', load_fixture('multi-witness-plan.json'))
        assert code == 200, plan
        code, alloc = desk.request('POST', '/allocation', {'name': 'relay-cohort'})
        assert code == 200, alloc
        print(f"  assignments: {json.dumps(alloc['assignments'], sort_keys=True)}")
        check('hardest witness ridge-hard goes to review',
              alloc['assignments']['ridge-hard'] == 'witness')
        check('extra witness ridge-second goes to training',
              alloc['assignments']['ridge-second'] == 'train')
        code, trained = desk.request('POST', '/training', {
            'name': 'relay-cohort', 'round': 'relay-cohort',
            'idempotency_key': 'multi-train-second', 'candidates': ['ridge-second'],
        })
        check('training records ridge-second',
              code == 200 and trained['used'] == ['ridge-second'],
              f"used={trained.get('used')} step={trained.get('current', {}).get('step')}")
        code, seen = desk.request('POST', '/witness', {
            'name': 'relay-cohort', 'round': 'relay-cohort',
            'idempotency_key': 'multi-witness-hard', 'candidates': ['ridge-hard'],
        })
        check('witness records ridge-hard with a passing margin',
              code == 200 and seen['metrics']['passes'] is True,
              json.dumps(seen.get('metrics'), sort_keys=True))
        code, view = desk.request('GET', '/allocation?round=relay-cohort', {})
        claims = {c['sample']: c['route'] for c in view['state']['claims']}
        check('both routes hold different witnessed samples',
              claims == {'ridge-hard': 'witness', 'ridge-second': 'train'}, str(claims))
        code, events = desk.request('GET', '/events?cycle=harbor-language', {})
        check('both deliveries are in history', len(events) == 2)


def main():
    print('Echopairs round-chain acceptance')
    print(f'repository: {ROOT}')
    print(f'run directory: {RUN_DIR}')
    scene_parity()
    scene_early_link()
    scene_live_round()
    scene_training_first()
    scene_multi_witness()

    section('ACCEPTANCE SUMMARY')
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    failed = sum(1 for _, ok, _ in CHECKS if not ok)
    for name, ok, detail in CHECKS:
        if not ok:
            print(f'  FAILED: {name} -- {detail}')
    print(f'\n{passed} passed, {failed} failed, {len(CHECKS)} checks total')
    if failed:
        print('ACCEPTANCE FAILED')
        return 1
    print('ACCEPTANCE PASSED: preparation parity, allocation, training, witness, '
          'restart replay and cross-entry guards all verified.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
