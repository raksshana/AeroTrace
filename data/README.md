# Data

The 2D prototype uses only **synthetic** data generated in memory from `configs/*.yaml`;
nothing needs to be downloaded.

- `raw/` — original recordings (e.g. EuRoC MAV, planned). Read-only, gitignored.
- `processed/` — normalized canonical streams derived from `raw/`. Gitignored.

Small deterministic fixtures for tests live in `tests/fixtures/` instead.
