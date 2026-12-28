# Changelog

## Unreleased

- Suppress trajectory prefixes and intervention paths jointly, and withhold another neighbouring `by_intent` cell when published totals bound a withheld one below the threshold. `paired_privacy_audit()` also reports small trajectory remainders.
- Publish paired snapshots together or not at all: `publish` refuses a branch with a semantic companion, and `semantic-refresh --publish` refuses a branch with a lexical snapshot. Legacy schemas and lowered thresholds are not publishable.
- Select the same capture of a session in the lexical and semantic censuses. Version the lexical cache by its rules and converters; the first refresh after upgrading rescans lexical sources.
- Keep JSON Lines records that contain U+2028, U+2029 or U+0085, tolerate out-of-range timestamps, and rescan after a truncated private cache.
- Report a shrinking census on standard error. Expected CLI failures print one line and exit 1, and `analyze` exits 1 when no input could be read. Add `--version`.

## 0.4.0

- Introduce joint `k`-anonymous `atif-analytics/semantic-v3` snapshot schema (`privacy: {min_count, min_sessions, cross_artifact: "joint-v1"}`):
  - Apply iterative 2D complementary suppression on `by_intent` (both turn counts and distinct sessions, including `tool_activity`/`verification_activity`/`other_tool` coupling and `>= 2` suppressed cells per row/column with positive residual) coupled directly to `flow-v1` stratum pooling so cross-artifact subtraction recovers zero sub-`k` cells and `paired_privacy_audit()` reports zero findings on jointly generated triples.
  - Pool harnesses below `min_count` or `min_sessions` into `{"harness": "Other", ...}` in `sources` with complementary suppression.
  - Apply `k`-anonymity and complementary residual suppression to `formal.{history_only, model_check_activity}`.
  - Keep full backwards-compatible validation for legacy `atif-analytics/semantic-v2` snapshots alongside `atif-analytics/semantic-v3`.
- Add configurable `publish.branch` support (and `atif-analytics publish --branch`) in `cli.py:publish()` and `semantic_runner.py:publish_semantic()`, validated via `encode_github_branch()` and defaulting to the repository's `default_branch` when omitted.
- Enforce `allow_nan=False` across JSON writes, digests, and GitHub snapshot uploads.

## 0.3.9

- Eliminate no-op GitHub commit churn when zero-input files increment `coverage.discovered`/`processed` without substantive aggregate changes, bundle `data/public-snapshot.json` into `publish_semantic()`'s single atomic Git tree commit when paired publication is enabled, hold `refresh.lock`/`semantic.lock` across publication, verify repo ownership in `cli.py:publish()`, and add 60s timeouts to all `gh` subprocess calls.
- Prevent IPC worker timeout desynchronization and blocking write deadlocks via monotonic `req_id` tagging, immediate worker termination on timeout/EOF/pipe/desync errors, non-blocking `select`-guarded `_write_all`, and bounded worker respawn in `semantic_runner.py`.
- Harden privacy across `flow.py` and `project.py`: enforce distinct-session support `>= k` in `flow.py:_coarsen_interventions`, add `paired_privacy_audit()` documenting `semantic-v2:by_intent`/`flow-v1` marginal coupling, enforce `unattributed_inputs` k-anonymity and cross-snapshot semantic residual checks in `project.py`, and strengthen `public_project_update_safe()` against small `unattributed_inputs`/`sessions` deltas and `int -> None` suppression flips on changed rows.
- Harden `safe_io.py` (`O_NONBLOCK` + `fchmod(0o600)` in `open_lock_file`, reject `NaN`/`Infinity` in `read_regular_json`, fail closed in `has_symlink_under`), remove duplicate `terraform` keyword in `core.py`, deflake `test_wrapper_redos_linear_time`, and upgrade CI to pinned Node 24 actions with job timeouts and env-bound matrix vars.

## 0.3.8

- Fix single-snapshot k-anonymity residual differencing in `flow.py` by enforcing independent complementary suppression on observable and unobservable pools.
- Require explicit review on newly emerging project rows (`public_project_update_safe`), retain previously cached settled entries for actively growing sessions without shrinking corpus counts, gate paired publication on lexical/semantic corpus parity, and enforce `semantic.lock -> project.lock` ordering.
- Harden worker IPC (`select` deadlines, leak-free cleanup, fd-1 protocol isolation, `allow_nan=False`), forward `max_file_bytes` to `trajectories()`, harden `diagnose.py` and `ensure_private_dir`, support Harbor `.gz` v2 detection, and align CI with ATIF-evals v0.1.11 and ATIF Visuals v0.1.7.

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
