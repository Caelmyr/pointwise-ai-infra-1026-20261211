# Field checks

Previewing a plan prepares a scope and objective report. Register the scope with `POST /plan` before calling `POST /training` or `POST /witness`. Both actions take a plan name and a list of eligible candidate IDs. A witness action measures a single sample. `/plan-events` lists the saved events, while `/events/compare` reads the difference between two event numbers in the same training cycle.
