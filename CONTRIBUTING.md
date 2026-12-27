# Contributing to RadInterAct

A reproducible scenario, a clearer setup step or a small regression test is a useful first contribution.

## Report a problem

[Open an issue](https://github.com/moeuu/RadInterAct/issues/new/choose). Include the tag or commit, OS, Python version, scenario, seed and the smallest command that reproduces it. For a native or GUI issue, include the backend, runtime versions and GPU. Describe what you expected and what actually happened.

Share only a minimal, public example. Remove local paths, credentials, private geometry and sensitive site data from screenshots and logs.

## Develop locally

From a fork or a local checkout, create a topic branch. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use Python 3.12.

```bash
uv sync --locked
uv run radcounter-validate configs/scenarios/analytic_free_space.yaml
uv run pytest tests/unit/test_scenario.py tests/unit/test_radiation.py
uv run ruff check radcounter tests
```

Run tests for the behavior you change. Native, Isaac Sim, ROS 2 and hardware tests have separate prerequisites. A documentation fix does not require repeating a robot mission. For the static site, run `npx http-server docs -p 8000` and open [the local preview](http://localhost:8000/).

## Model and integration changes

- Keep units and coordinate frames explicit. Distinguish expected rates, sampled counts and dose.
- Pass observations and beliefs to planners. Keep simulated source truth on the simulator side.
- For surface changes, read the [authoring rules](docs/decontamination-authoring-rules.md). Use the visible activity-bearing mesh for both treatment and emission. Include a failure case where contact or transfer does not occur.
- For transport changes, report the model, seed, history budget and reference assumptions. Keep failed or unresolved cases visible.
- Submit source and small redistributable fixtures. Keep run directories, large binaries, external robot models and private measurements out of the pull request.

## Submit a pull request

Explain the problem, the change and how you checked it. Link a relevant issue if one exists. Include a screenshot for visible changes and state which optional integrations you tested. Please credit third-party work and include its license information. Contributions are made under the [project license](LICENSE).
