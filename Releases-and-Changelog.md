<!-- source: CHANGELOG.md, CONTRIBUTING.md §7, README.md -->

# Releases and Changelog

NNx version history is maintained in [CHANGELOG.md](https://github.com/thekaveh/NNx/blob/main/CHANGELOG.md) in the repository. The file follows the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

Do not mirror the changelog here — it is a large, actively-updated file. Read it directly in the repository.

## Release process

NNx uses [release-please](https://github.com/googleapis/release-please-action) for automated version bumps, changelog generation, and tagging. The end-to-end flow:

1. Every merge to `main` with a [Conventional Commit](https://www.conventionalcommits.org/)-style title (`feat:`, `fix:`, `chore:`, `docs:`, etc.) updates a long-lived "Release" PR maintained by `release-please.yml`. The PR accumulates the next version number and `CHANGELOG.md` diff based on commit types since the last tag.

2. A maintainer reviews and merges the Release PR when ready to ship. That merge pushes a `v*` tag.

3. The tag push fires `release.yml`: full test matrix (Python 3.10 / 3.11 / 3.12) → build → OIDC-trusted publish to PyPI (gated by the `pypi` GitHub Environment's approval rule) → `verify-published` confirms `pip install thekaveh-nnx==X.Y.Z` works from a clean venv.

## Versioning scheme

Pre-1.0 versioning:

- `feat:` commits trigger a **minor bump** (`0.X.0`)
- `fix:` and most other types trigger a **patch bump** (`0.X.Y`)

API stability promise: public APIs are not renamed or removed without a deprecation shim. On-disk `runs/<id>/` format is not changed without a versioned reader. See [[Status-and-Roadmap]] for the full stability promise.

## Installing a specific version

```bash
pip install "thekaveh-nnx==0.2.0"
```

Distribution name on PyPI is `thekaveh-nnx`; import path is `import nnx`.

## See also

- [CHANGELOG.md](https://github.com/thekaveh/NNx/blob/main/CHANGELOG.md) — full release history
- [[Status-and-Roadmap]] — alpha status, stability promise, planned follow-ups
- [[Contributing]] — how to write Conventional Commit titles and `[Unreleased]` entries
