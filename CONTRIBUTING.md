# Contributing

Thanks for helping. Small, focused pull requests are the easiest to review.

By contributing you agree that your work is released under the project's [Apache License 2.0](LICENSE).

## Set up

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,boosting,torch]"      # macOS: XGBoost and LightGBM also need `brew install libomp`
cd web && npm ci && npx playwright install chromium && npm run build && cd ..
```

## Check your change

| What | Command |
|---|---|
| Lint, format, types | `ruff check mpa tests scripts && ruff format --check mpa tests scripts && mypy` |
| Python tests (about 3 minutes) | `pytest -q` |
| Web types and build | `cd web && npm run build` |
| Browser and accessibility tests | `cd web && npm run test:e2e` (after a build, with the venv active) |

CI runs all of these, with the Python tests on Linux, macOS and Windows, on both x86-64 and ARM64 processors.

## Rules that keep results trustworthy

- **Never invent a number.** A value that cannot be computed is reported as `unavailable` with a reason, not as 0 or -1.
- **Never evaluate on training rows.** Preprocessing is fitted on the training split only.
- **Say what is estimated.** Benchmark values carry `measured`, `estimated` or `unavailable`.
- **No mocked model results in tests.** Injected faults are fine if the test says so.
- **Do not change the meaning of an existing API field.** Adding fields is fine; breaking changes need `/api/v2`.
- Treat uploaded files as hostile: no code may run while a file is inspected.

A bug fix needs a test that fails without it. If the API schema changes, run `npm run gen:api` in `web/` while `mpa serve` is running, and commit `src/schema.d.ts`.

## Adding a framework

Subclass `ModelAdapter` (`mpa/engine/adapters/base.py`) and register it in `registry.py`, or ship it in your own package through the `mpa.adapters` entry-point group. `boosting_adapter.py` is the shortest example. A framework is listed as supported only when a test trains, saves, reloads and evaluates it.

## Contributing measurements

The trade-off predictor is only valid for the device it was measured on. Runs from other machines are the most useful thing you can contribute: run the two commands in the README's Advisor section, then open an issue and attach the `.jsonl` file. It contains hardware details (CPU model, cores, memory, OS) and package versions, and no personal data.
