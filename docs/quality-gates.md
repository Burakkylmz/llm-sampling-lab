# Quality Gates and Release Readiness

The repository uses four GitHub Actions workflows. A green local test run does
not replace GitHub CI; CI must pass on the actual proposed pull-request commit.

## 1. Python Quality

`.github/workflows/python-quality.yml` runs on pull requests, pushes to
`main`, and manual dispatch.

- Tests the **locked** `uv.lock` environment on Linux and Windows (Python 3.12).
- Runs the full pytest suite, syntax compilation, and read-only release preflight.
- Runs a **scoped** Ruff lint check and strict mypy analysis for the new release
  validator. The existing project source has **not** been declared fully lint-
  clean or mypy-clean. Extending the static-analysis scope is future work.

Local equivalent:

```powershell
uv sync --locked --group dev --python 3.12
uv run --no-sync pytest -q
uv run --no-sync python -m compileall -q src scripts streamlit_app.py
uv run --no-sync python scripts/release_check.py
uvx ruff@0.17.5 check --select E4,E7,E9,F scripts/release_check.py tests/test_release_check.py
uvx mypy@2.4.1 --strict scripts/release_check.py
```

## 2. Docker Smoke

`.github/workflows/docker-smoke.yml` builds the UI image, starts the
container using its automatically allocated loopback host port, calls
`/_stcore/health`, verifies `streamlit_app.py` is available in the running
container, and checks the packaged CLI's `--help` output.

The workflow does **not** make live Groq/OpenAI calls or require Ollama models.
The CI container is cleaned up even after failure. On Windows, the local helper
`scripts/start-ui.ps1` performs a comparable Streamlit HTTP-readiness check.

```powershell
docker compose config --quiet
.\scripts\start-ui.ps1
docker compose ps
```

## 3. Python Dependency Audit

`.github/workflows/dependency-review.yml` runs **pip-audit** against the
actual pinned **runtime** versions exported from `uv.lock`. It checks pull
requests, pushes to `main`, weekly scheduled runs and manual dispatches.
The workflow fails on any known vulnerability reported by the audit tool;
it does **not** bypass a failed scan.

The original GitHub dependency-review action could not read the repository's
dependency diff API (HTTP 403). This standalone audit does not depend on that
GitHub API or GitHub Dependency Graph settings. It differs from GitHub's
dependency-diff review: it scans the entire locked Python **runtime** dependency
set rather than exclusively newly introduced packages. It does not audit
the development dependency group, JavaScript packages, base-container image
vulnerabilities, or repository source-code security issues.

To reproduce the security gate locally:

```powershell
uv export --locked --no-dev --no-emit-project --format requirements-txt --output-file audit-requirements.txt
uvx pip-audit@2.10.1 --disable-pip --no-deps -r audit-requirements.txt
```

Workflow permissions are read-only. No cloud-provider tokens are required.
New vulnerability advisories can cause a previously green lockfile to fail on
the scheduled run. Investigate and update affected dependency versions;
never silence findings with a blanket `continue-on-error`.

## 4. Manual Release Candidate

`.github/workflows/release-candidate.yml` can be launched manually once a
real Git tag exists. It checks out that tag, verifies that the tag equals the
version in `pyproject.toml` (for example `v0.1.0`), runs pytest, builds the
source and wheel distributions using `uv build`, validates their package
metadata using Twine, and uploads short-lived workflow artifacts.

This workflow **does not publish to PyPI or create a GitHub Release**.

Before tagging, decide on the new semantic version, update `pyproject.toml`,
refresh the dependency lock if required, merge passing CI changes, and create
an immutable annotated tag on the approved commit. Avoid rewriting published
release tags.

## Recommended branch protection

After the new workflows have run successfully on the upstream repository,
enable branch protection/rulesets for `main`: require pull requests, enforce
successful Python and Docker checks, and review changes before merging. Exact
required-check names should come from the *actual* successful CI run. Do not
select checks that do not exist.

## Known limitations

- CI is new and must be validated on GitHub-hosted runners.\n- Python dependency audit checks locked runtime packages only; it does not\n  replace container-image scanning or secret scanning.
- Ruff and mypy checks are deliberately scoped; the whole codebase is not yet
  statically verified.
- Docker smoke verifies the UI startup and CLI wiring, not model quality.
- Existing reported performance differences may be affected by provider load,
  hardware contention, sample size, and incomplete runtime metadata.
