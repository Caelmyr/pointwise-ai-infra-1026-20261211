# Field checks

Previewing a plan prepares a scope and objective report. Register the scope with `POST /plan` before calling `POST /training` or `POST /witness`. Both actions take a plan name and a list of eligible candidate IDs. A witness action measures a single sample. `/plan-events` lists the saved events, while `/events/compare` reads the difference between two event numbers in the same training cycle.

## Round allocation chain

For a round that contains an independently witnessed hard negative, register the preparation and create an allocation before consuming samples:

```bash
export PYTHONPATH=src
python3 -m echopairs --journal /tmp/echo-chain.db request POST /plan fixtures/relay-plan.json
cat > /tmp/allocation.json <<'JSON'
{"name": "relay-cohort", "policy": "witness-first"}
JSON
python3 -m echopairs --journal /tmp/echo-chain.db request POST /allocation /tmp/allocation.json
```

`witness-first` reserves the hardest qualified witness (`ridge-hard`) for `POST /witness` and leaves the ordinary valid negative (`marina-easy`) for `POST /training`. The `training-first` policy instead routes `ridge-hard` into training and leaves the review route without a qualified sample. When two or more qualified witnesses exist, the default rule assigns different samples to the two routes automatically.

Round-bound deliveries add `"round": "relay-cohort"` and a stable `"idempotency_key"` to the action body. Retry the exact same body after a lost reply or process restart; the desk returns the original confirmation with `"replayed": true` and the model advances once. A training request for a witness-owned sample, or a witness request for a training-owned sample, returns HTTP 409 and is recorded as a denied attempt.

Query the chain state:

```bash
python3 -m echopairs --journal /tmp/echo-chain.db request GET '/allocation?round=relay-cohort'
python3 -m echopairs --journal /tmp/echo-chain.db request GET '/rounds?cycle=harbor-language'
python3 -m echopairs --journal /tmp/echo-chain.db request GET '/model?cycle=harbor-language'
python3 -m echopairs --journal /tmp/echo-chain.db request GET '/events?cycle=harbor-language'
python3 -m echopairs --journal /tmp/echo-chain.db request GET '/usage?cycle=harbor-language'
```

The runnable acceptance proof (fixture parity, early-link cutoff distinction, live allocation/training/witness, CLI restart replay and cross-entry claim rejection) is:

```bash
python3 scripts/accept_chain.py
```

It writes its live journal and request files under `/tmp/echopairs-chain-run` (override with `ECHOPAIRS_ACCEPT_DIR`).
