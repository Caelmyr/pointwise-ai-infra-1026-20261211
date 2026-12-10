# Pair, evidence and training contracts

A plan includes the textual cycle name, pair clip IDs, sample observations, an evidence cutoff and links. Each rank batch contains `rows` and a corresponding string mask. Active observations contain a fixed-width `vector`, a nonnegative `quality`, `station` and optional `witnessed` flag. Approved links connect tracked clips and are effective through the inclusive cutoff. Current disagreements between reviewers remove an edge from the equivalence graph.

Physical rank packing is canonical: masked-out rows (including hostile padding cells) are never parsed, ranks may be reordered and clips may be re-split into different microbatches; the restored scope, content checksum, candidate order and loss are identical. Evidence whose `observed` tick is later than the cutoff is ignored with reason `later`; a future alias therefore leaves its transcription in the candidate pool (where its dot product may be the highest) instead of merging it into the positive family.

Training uses a contrastive positive against weighted negatives and updates the similarity calibration gain. The schedule carries temperature, gain and an optional quality floor. The stable objective shifts each logit by `gain * score / temperature + log(weight)`, uses shifted log-sum-exp normalization over strictly positive weights, and returns the loss, analytic gain gradient and positive probability. Empty negative selections cannot produce a training update. Witness evaluation uses an independently qualified negative (`witnessed=true` and weight above the floor) and reports a signed margin under the current model with its logistic loss and pass flag; a witness delivery never advances step or gain.

## Round allocation and usage exclusivity

A **round** is an allocation context bound to a registered plan name and its preparation checksum (`POST /plan` first; `POST /allocation` with `{name, policy?, round?}`). The deterministic rule classifies every prepared candidate:

- witness-qualified candidates are `witnessed=true` with weight above the schedule floor, ranked by descending anchor dot score (hardest near-positive first);
- ordinary negatives are valid non-witnessed candidates;
- policy `witness-first` (default) assigns the hardest qualified witness to the `witness` route, every additional qualified witness and all ordinary negatives to `train`;
- policy `training-first` assigns the hardest qualified witness to `train` as the discriminative hard negative and leaves additional qualified witnesses to `witness`;
- candidates at or below the quality floor receive no route and carry the reason.

The allocation document returns every participating sample with score, weight, station and eligibility flags, the assignment and reason for each sample, the composition `excluded` map (for example `positive_alias`), prerequisite checks for both routes, and planned numeric metrics under the prepared schedule.

Round-bound `POST /training` and `POST /witness` requests carry the optional `round` and `idempotency_key` fields. Inside one journal transaction the desk verifies the allocation checksum, enforces the assignment, and records a `round_claims` row with primary key `(round, sample)` for every consumed witnessed sample. Consequently:

- a witnessed sample assigned to one route is rejected (HTTP 409) from the other route;
- a witnessed sample already claimed by a delivery is rejected on any second non-replay consumption;
- rejected cross-use attempts are stored in `round_attempts` and never enter the activity event feed or move the tower.

A delivery with an `idempotency_key` is deduped through `delivery_receipts`: the first commit stores the original confirmation and a canonical request fingerprint; a restarted re-send with the same key and fingerprint returns the original report (marked `replayed`) without inserting another event or advancing gain/step. Reusing a key with a different request fingerprint is a 409. Requests without `round` keep the legacy open semantics (for example repeated witness measurements of the same clip).

`GET /allocation?round=...` (or `?name=...`, where the default round equals the plan name) returns the allocation plus live `state`: claims, denied attempts, round-filtered events, per-route status (`ready`, `recorded`, `unavailable`) and impact (steps/gain delta for training; margins/pass count for witness). `GET /rounds?cycle=...` lists rounds with claim counts; `GET /usage?cycle=...` counts sample/action uses across the event feed; `GET /model`, `/events`, `/event` and `/events/compare` remain the model and history read-backs.

The end-to-end acceptance driver is `python3 scripts/accept_chain.py` (47 checks over the supplied fixtures, including a real CLI-process restart and cross-entry claim attempt).
