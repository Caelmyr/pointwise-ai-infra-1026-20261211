# Echopairs

Echopairs prepares bilingual radio-transcript pairs for a dual-tower retrieval model and records training and field-witness outcomes.

## Run locally with Python 3.11

```bash
export PYTHONPATH=src
python3 -m unittest discover -s tests -v
python3 -m echopairs --journal /tmp/echo-demo.db demo
python3 -m echopairs bench --size 1600 --passes 6
python3 -m echopairs fuzz --size 181 --passes 12
```

## Run a pair preview

```bash
python3 -m echopairs --journal /tmp/echo-shift.db request POST /preview fixtures/relay-plan.json
python3 -m echopairs --journal /tmp/echo-shift.db request POST /plan fixtures/relay-plan.json
python3 -m echopairs --journal /tmp/echo-shift.db request POST /training fixtures/harbor-train.json
python3 -m echopairs --journal /tmp/echo-shift.db request GET '/model?cycle=harbor-language'
```

`request` and `serve` share the same routes. Use `/audit` to inspect evidence and capture counts, `/schedules` for temperature comparisons, or `/scoreboard` for training and field outcomes.

## Round chain acceptance

The preparation parity, cutoff distinction, sample-usage allocation, idempotent restart replay and cross-entry guard are exercised end to end by:

```bash
python3 scripts/accept_chain.py
```

The script compares `fixtures/relay-plan.json` with `fixtures/split-plan.json` (item-by-item, reordered ranks and dirty padding), distinguishes `fixtures/early-link.json` (approval tick outside the cutoff), then runs a real allocation, training (`fixtures/harbor-train.json` -> `marina-easy`), witness (`fixtures/ridge-witness.json` -> `ridge-hard`), a CLI-process restart replay of the original training, and the rejected cross-entry claim on the occupied witness sample. New chain routes: `POST /allocation`, `GET /allocation`, `GET /rounds`; round-bound `/training` and `/witness` accept `round` and `idempotency_key`. See `docs/SPEC.md` and `docs/OPERATIONS.md` for the contract and commands.

## Optional deployment

```bash
docker compose up --build
```
