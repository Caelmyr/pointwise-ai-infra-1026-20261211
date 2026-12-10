# Pair, evidence and training contracts

A plan includes the textual cycle name, pair clip IDs, sample observations, an evidence cutoff and links. Each rank batch contains `rows` and a corresponding string mask. Active observations contain a fixed-width `vector`, a nonnegative `quality`, `station` and optional `witnessed` flag. Approved links connect tracked clips and are effective through the inclusive cutoff. Current disagreements between reviewers remove an edge from the equivalence graph.

Training uses a contrastive positive against weighted negatives and updates the similarity calibration gain. The schedule carries temperature, gain and an optional quality floor. Witness evaluation uses an independently qualified negative and reports a signed margin under the current model. Empty negative selections cannot produce a training update.
