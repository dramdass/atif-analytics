# Changelog

## 0.3.7

- Add configurable `settle_seconds` to defer actively growing transcript files during scans, fixing census drift livelocks.
- Gate paired publication on matching population, preserve accurate diagnostic status ordering, and prevent k-anonymity differencing leaks across project companions.
- Harden JSON/file I/O (`O_NOFOLLOW`, bounded reads, safe writes), sanitize GitHub API URLs and auth handling, set `LITELLM_LOCAL_MODEL_COST_MAP=True` for offline workers, and align CI with ATIF-evals v0.1.10 and ATIF Visuals v0.1.6.

## 0.3.6

- Use the hardened Evals v0.1.9 receipt join; reject lossy JSON numeric variants and no-follow file handling in the shared bridge.
- Treat malformed falsey partial-capture flags as unobservable, including standalone semantic analytics. No collector or snapshot migration.

## 0.3.5

- Add a local receipt diagnostic delegated to ATIF-evals v0.1.8. It returns only matched outcome counts and keeps decision-only captures ineligible as full trajectories.
- Check the shared synthetic receipt fixture with the pinned Evals command in cross-repo CI. No collector, publication or snapshot migration.

## 0.3.4

- Reject ATIF v2-only snapshots and event streams explicitly; v1 remains the supported input format.
- Verify dual-write Harbor trials normalize exactly once with their external verifier outcome.
- Pin compatibility CI to exact locked Evals v0.1.7 and Visuals v0.1.5 sources, Python, uv, Node, and action revisions.

## 0.3.3

- Add local diagnostic report and optional bounded private review queue using ATIF-evals response windows.
- Fix review-bundle fingerprint/selection contract and recheck sources during export.
- Checked-in synthetic demo and regression tests; no public snapshot changes.

## 0.3.2

- Recheck source census and nested Harbor artifact identity; retain last-good lexical aggregate.
- Require distinct-session support in each disclosed project partition and use a versioned projects-v2 policy marker.
- Preserve existing project companions on paired releases and gate count disclosure/floor changes.
- Add offline Python-to-JavaScript producer/consumer integrity tests.
- Source-only release: public snapshots unchanged. Cache fingerprint revision requires complete rescan before publication.
