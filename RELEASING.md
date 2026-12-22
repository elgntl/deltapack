# Releasing to PyPI

Releases are published by GitHub Actions (`.github/workflows/release.yml`) with
PyPI trusted publishing, so no PyPI token is ever stored.

## One-time setup

1. Sign in at https://pypi.org (create an account and turn on 2FA if needed).
2. Go to **Your account → Publishing → Add a new pending publisher**, choose
   **GitHub**, and enter:
   - PyPI project name: `deltapack`
   - Owner: `elgntl`
   - Repository name: `deltapack`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
3. On GitHub, open the repository's **Settings → Environments** and create an
   environment named `pypi` (optionally require your approval before it runs).

## Each release

1. Set `version` in `pyproject.toml` and `__version__` in `deltapack/__init__.py`.
2. Commit and push to `main`.
3. On GitHub, open **Releases → Draft a new release**, type the tag (`v` + the
   version, e.g. `v0.2.2`), choose "Create new tag on publish", target `main`,
   and click **Publish release**.

The workflow runs the tests, builds, checks that the tag matches the version, and
publishes. A version can be uploaded to PyPI only once.
