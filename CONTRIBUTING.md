# Contributing to Heatcast

Thanks for your interest! Heatcast is a Home Assistant custom integration: a learned thermal model per room with preheat timing.
Contributions of every size are welcome. Please read the [Code of Conduct](CODE_OF_CONDUCT.md) first.

## Ways to help

- **Report bugs** with the [bug report form](https://github.com/giogandola98/ha-heatcast/issues/new/choose). Attach the redacted diagnostics file (see [Privacy](#privacy)) and debug logs.
- **Test betas and pre-releases** and tell us what worked or not.
- **Translate**: add or improve a language (see [Translations](#translations)).
- **Improve the docs**: README, examples, troubleshooting, typos.
- **Tune the model**: physics, estimators and evaluation live in `rtm_core/`; `scripts/replay/` refits and scores a diagnostics dump offline.
- **Write code**: pick an open issue, or start a thread in [Discussions](https://github.com/giogandola98/ha-heatcast/discussions) before a larger change.

Questions and ideas belong in [Discussions](https://github.com/giogandola98/ha-heatcast/discussions); issues are for actionable bugs and feature requests.

## Development setup

Python 3.13 or newer (as in `pyproject.toml` and CI).

```bash
git clone https://github.com/giogandola98/ha-heatcast.git
cd ha-heatcast
python -m venv .venv
source .venv/bin/activate
pip install -r requirements_test.txt
```

## Architecture

- `custom_components/room_thermal_model/rtm_core/` is the **core package**: the model, with no Home Assistant imports. The core uses only the standard library plus `numpy` (declared in `manifest.json`). It is unit-tested on its own and must stay importable without HA.
- The rest of `custom_components/room_thermal_model/` is the **Home Assistant glue**: config flow, coordinator, entities, storage, diagnostics, services and `strings.json`. Keep logic out of it; call into the core.
- Put new modelling or decision logic in the core, with a pure test in `tests/model`. Do not add dependencies to the core without discussing it first.

## Tests, lint and the baseline gate

```bash
python -m pytest tests -q          # everything
# Regression gate on the synthetic rooms (part of the model tests)
python -m pytest tests/model/test_baseline_gate.py -q
python scripts/simulate.py --days 14      # simulation smoke test, as in CI
ruff check .
ruff format --check .              # or `ruff format .` to fix
```

Tests live in `tests/model` (pure model tests, no Home Assistant) and `tests/integration` (HA test harness). CI runs `pytest tests/model`, `pytest tests/integration`, `scripts/simulate.py --days 14`, `ruff check`, `ruff format --check`, hassfest and HACS validation.

### The baseline gate

`tests/model/test_baseline_gate.py` compares the preheat accuracy on synthetic rooms with the
frozen numbers in `tests/model/baseline_v05.json` (1 % tolerance). The frozen reference model
lives in `tests/baseline_v05/` and is excluded from ruff.

If a change legitimately moves the numbers (for example in `synthetic.py`, `grid.py` or
`ModelConfig`), regenerate the file with
`python -m pytest tests/model/test_baseline_gate.py --update-baseline`, commit it, and
explain in the PR why the new numbers are better or acceptable.

## Coding style

- ruff with the settings in `pyproject.toml` (line length 100, rules E, F, W, I, UP, B, SIM). Run `ruff format .` before committing.
- Type hints on new code; docstrings for non-obvious logic; comments explain *why*.
- Entity names, services and options are user-facing: avoid breaking them. The integration domain (`room_thermal_model`) is planned to become `heatcast` at 1.0, with a migration, so do not hard-code it in new places unnecessarily; use the constant in `const.py`.

## Commits and pull requests

- Small, focused PRs; one topic each. Open a draft early if you want feedback.
- Add or update tests for every behaviour change; fix bugs with a regression test first when practical.
- Explain *what* and *why* in the description. There is no CHANGELOG file yet; describe user-visible changes in the PR description (they go into the release notes).
- Fill in the PR template checklist. CI must be green.
- Use clear, imperative commit messages (for example `Fix preheat lead when outdoor sensor is missing`).

## Translations

User-facing text lives in `custom_components/room_thermal_model/strings.json` (English source) and `custom_components/room_thermal_model/translations/<lang>.json`. Currently: de, en, fr, it. Keys must match `strings.json` exactly in every file; only the values change. To add a language, copy `en.json` to `<lang>.json` and translate the values; keep placeholders such as `{name}` untouched.

## Privacy

Never post raw diagnostics, logs, screenshots or fixtures containing locations, addresses, device names that identify people, IP addresses or tokens. Attach only the redacted file from Settings → Devices & services → Heatcast → zone → **Download diagnostics**. Diagnostics contain room temperatures and heating history; they are redacted, but skim them before posting.
Test fixtures must be synthetic; no real personal data.

## AI-assisted contributions

AI tools are allowed for small, non-invasive changes that are tested on a real setup with logs attached to the pull request: see the [AI policy](AI_POLICY.md).

## Licence

By contributing you agree that your contribution is licensed under the repository's [MIT licence](LICENSE).
