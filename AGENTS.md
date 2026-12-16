# Agent guide

This repository maintains standalone driving world-model inference and benchmark
recipes. Robot action and driving-policy workflows belong in robotics-policies;
physics engines belong in robotics-simulators.

Read README.md, docs/recipes.md and the relevant source pins before changing a
model integration. Historical results apply only to their recorded configuration.
Do not mark the packaged staging layout or a fresh install as GPU-validated
without a new reviewed run.

Keep source checkouts, environments, weights, data and raw logs in configured
runtime storage. Use provided examples. Inspect allocations before one bounded
GPU run at a time. Preserve third-party notices verbatim. Write documentation
in English and keep code blocks, parameters and citations intact during edits.

Run `python3 tools/check_repository.py` and `git diff --check` before publication.
