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

## Optional deployment

```bash
docker compose up --build
```
