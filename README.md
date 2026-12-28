# ATIF Analytics

ATIF Analytics measures topics, human interventions and recorded agent actions.
It uses [ATIF](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md)
as its input format and shares adapters and review tools with
[ATIF-evals](https://github.com/dramdass/atif-evals). The
[ATIF Visuals](https://github.com/dramdass/atif-visuals) renders the aggregate contract.
The [live atlas](https://dramdass.com/labs/chat-analytics/) is one public instance.

```mermaid
flowchart LR
  H[Harness logs] --> E[ATIF-evals normalization]
  A[ATIF files] --> C[Local analytics]
  E --> C
  C --> S[Public aggregate]
  S --> D[ATIF Visuals]
  D --> W[Site or static host]
  C --> R[Private review windows]
  R --> V[ATIF-evals blind review and calibration]
  V --> C
```

The collector runs on the machine with the transcripts. Public snapshots
contain counts, dates and fixed class labels. They exclude messages, tool
arguments, paths and session identities.

## Run

Direct ATIF requires Python 3.11+ and no additional dependencies.

```sh
python -m atif_analytics analyze ./atif --harness ATIF
python -m unittest discover -s tests -v
```

For harness adapters, use the tested ATIF-evals v0.1.12 release and its locked dependencies.
The in-memory interface avoids persistent intermediate converted files.
Direct ATIF supports v1.0–1.8 only; v2-only event streams and snapshots are not
supported. A dual-write Harbor trial uses its v1 snapshot once.

From this repository, install the pinned sibling environment:

```sh
git clone --branch v0.1.12 https://github.com/dramdass/atif-evals.git ../atif-evals-v0.1.12
uv --directory ../atif-evals-v0.1.12 sync --locked --python 3.13.13
../atif-evals-v0.1.12/.venv/bin/python -m atif_analytics refresh --config ~/.config/atif-analytics/config.json
```

Copy [the example config](examples/config.example.json) outside the repository
and set explicit sources. Use only logs you have permission to analyze.

| Input | Adapter |
|---|---|
| ATIF | `atif` |
| Claude Code | `claude-session`, `claude-stream` |
| Claude interactive history | `claude-history` (user inputs only) |
| Codex | `codex-session` |
| Pi | `pi-session` |
| Gemini CLI JSON and JSONL | `gemini-session` |
| Antigravity transcript | `antigravity-transcript` (message projection) |
| OpenInference OTLP JSON | `otel` |
| Other export formats | `openai-chat`, `inspect-log`, `harbor-job` |

Gemini CLI [local telemetry](https://geminicli.com/docs/cli/telemetry/) and
Antigravity's [transcript hooks](https://antigravity.google/docs/hooks/)
provide additional capture options. The availability of user prompts and
observations depends on the instrumentation.

Claude history identifies indexed human sessions. Full transcripts take
precedence over history by session ID. Unindexed SDK runs are excluded.
Codex collection can restrict source types to human-facing sessions. Missing
agent steps and tool calls cannot be recovered. Avoid loading another export
of the same session with an unrelated identifier.

The collector processes bounded batches. It caches counts and private
closed-label turn indexes, tracks skipped or failed files, and resumes
incomplete scans.

## Semantic analysis

Optional local semantic analysis uses
`BAAI/bge-small-en-v1.5` at revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
Pre-cache the model and install the `semantic` dependencies in a local Python
environment. Set `semantic.python` and enable the module in the private config.
The model worker runs offline using MPS or CPU.

```sh
python -m atif_analytics semantic-refresh --config ~/.config/atif-analytics/config.json
```

The classifier uses rule cues and cosine similarity to fixed anchors. A second
pass considers nearby human inputs and prior agent prose. Context can resolve
a follow-up's subject, including mixed discussions. Writing, product, career
and personal topics are separate classes.

An optional residual worker uses a pre-cached MLX
`Qwen3-4B-Instruct-2507-4bit` model, revision
`50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`. Configure
`semantic.residual.python` and `semantic.residual.model_path`. It chooses
a closed label twice with permuted choices and accepts agreement. The classifier abstains on disagreement
or insufficient evidence.

The atlas distinguishes direct, context-attributed and model-adjudicated
inputs. Intent labels describe hypotheses, experiment design, corrections,
architecture decisions, requests to build or change code, approvals and other input.
These rules and model thresholds need calibration against independent human labels. In classifier v7, explicit miscellaneous input and abstention are distinguished in the flow snapshot (legacy semantic-v2 combines them as `other`). Private `semantic.topic_aliases` may map known literal project phrases to existing topic classes. Aliases never leave the machine; their configuration can affect topic coverage.

For an intervention with a retained agent response window, the collector
counts tool activity, responses and verification-like calls before the next
human input. History-only and message-only captures have separate coverage.
A tool call does not prove success or causal contribution. Formal-method
markers count explicit references and recorded model-check invocations.

## Conversation flows

The paired `atif-analytics/flow-v1` snapshot contains counts of complete observed intervention paths (human intent → capture → recorded action → next human move). These are actual window-level combinations, not products of independently aggregated marginals. Actions are exclusive: `not_observable` for partial capture, `verification_like` for a lexical verification tool marker, `tool_activity` for other recorded tool calls, `response_only` for agent text, and `no_response` when nothing is recorded. A verification-like call is not a verified success. `unknown` means a next input exists but intent was not resolved; `none` means no later human input was retained in that capture. The second flow contains up to the first four human moves of each deduplicated session, with explicit terminal or continuation markers. Neither chart measures causal impact or complete conversation length.

Rare paths are coarsened with default minimum count 5 across both turn counts and distinct sessions, including an independent observable/unobservable complementary suppression guard; totals reconcile without exposing independent rare cross-tabs. Configuration `semantic.flow_min_count` can increase the threshold (minimum 5). Starting in v0.4.0, `aggregate_semantic()` emits `atif-analytics/semantic-v3` with `privacy: {"min_count": k, "min_sessions": k, "cross_artifact": "joint-v1"}`: `by_intent` applies iterative 2D complementary suppression aligned directly with `flow-v1` stratum pooling (`null` means withheld, not zero), small harnesses pool into `"Other"` in `sources`, and small `formal` sub-counts are suppressed so cross-artifact subtraction recovers zero sub-`k` cells. Legacy `atif-analytics/semantic-v2` snapshots remain valid for readback and auditing; use `atif_analytics.flow.paired_privacy_audit(semantic, flow, projects)` locally to verify zero cross-artifact coupling across a published triple. Both files have matching metadata and a SHA-256 binding computed over canonical JSON, excluding generation time. The digest checks pairing and integrity; it is not an authenticity signature. [Synthetic flow](examples/synthetic-flow.json) and [paired semantic example](examples/synthetic-semantic-flow.json) contain fictional counts only. Readers must validate the pair before drawing flows. ATIF v2 is not supported by the v1 adapter.

## Public project attribution (opt-in)

Configure a private `projects.public` map of public IDs to literal aliases
and absolute roots of verified workspaces. Do not include confidential project
names. A unique explicit name reference takes precedence over a workspace
association. Multiple explicit matches abstain. Unmatched inputs stay
unattributed. These are associations, not proof that each input implements the
project. A session may contribute to more than one public project.

The collector replays normalized ATIF locally and aligns accepted user inputs
with cached intent and action windows. It caches closed labels privately,
invalidating them when the source, configuration or retained record changes.
The optional `atif-analytics/projects-v2` companion snapshot matches the
semantic aggregate by digest, coverage and population. A public project needs
at least five distinct retained sessions. Rare attribution or outcome bins
are withheld. Project IDs and counts are the only project-specific fields.
Private session IDs, aliases and workspace roots never enter Git.

Only after you have approved publishing the named aggregates, set
`projects.publish` to true and specify the permitted IDs in
`projects.publish_ids`. The publisher updates all enabled companions together,
retaining the prior public snapshot if replay is incomplete. IDs outside the
publication allowlist stay unattributed even if local evidence exists. Repeated
public releases also require each changed existing project row to accumulate
at least the configured minimum change in distinct sessions and disclosed
counts. This batches small differences rather than exposing them through Git
history; it is not a formal differential-privacy guarantee. A shrinking or
removed named project requires explicit review.

A consuming site can link each approved public project ID to its public case
study or reproducible artifacts. Do not publish raw trajectories from private
sessions merely because a project is public.

## Diagnose recorded collaboration

Turn a batch of ATIF trajectories into a local review plan without a model,
embedding download, upload, or a collector config. The report groups observed
response windows, evidence-request wording and candidate review slices using the
same response-window semantics as ATIF-evals. It distinguishes partial capture
(where tool follow-through is not observable) from full capture. Counts indicate
**places to inspect**, not independently established failures or success rates.
Evidence and corrective wording are deterministic lexical markers; they are
not the semantic intent classifier used by the collaboration dashboard. Report
counts are not directly comparable to that population or its intervention labels.

Run the synthetic, checked-in fixture from the repository root (Python 3.12+):

```sh
../atif-evals-v0.1.12/.venv/bin/python -m atif_analytics diagnose examples/diagnose
```

The exact expected output is [here](examples/diagnose-expected.json). In six
recorded inputs across two trajectories, three response windows are observable;
the partial capture is not counted as missing verification. Two observed
evidence-marker inputs have no verification-like recorded call, one is followed
by no response, and the report identifies candidate review slices.

**Selected vendor logs without persistent converted artifacts:** use the same
normalizers as ATIF-evals, one explicit format at a time. Some Harbor adapters
copy the selected source into a private temporary directory for conversion and
remove it when finished. Set `TMPDIR` to an approved private writable location
if needed. No live corpus config or cache is accessed or changed. For example, in the pinned environment:

```sh
python -m atif_analytics diagnose --from codex-session /path/to/selected-session.jsonl
python -m atif_analytics diagnose --from claude-session /path/to/selected-session.jsonl
```

Other shared formats include `pi-session`, `gemini-session`,
`antigravity-transcript`, `otel` and `claude-history`. A history file includes
all eligible records in that file; select smaller authorized files when needed.
A diagnostic report covers only explicitly selected traces, not the collector’s
deduplicated global corpus. To inspect a vendor candidate in the review UI, use
the exact same, unchanged source and pinned normalizer for both commands:

```sh
umask 077
mkdir -p "$HOME/private-atif/review-codex"
python -m atif_analytics diagnose --from codex-session /path/to/selected-session.jsonl \
  --private-queue "$HOME/private-atif/codex-queue.json"
atif-evals convert /path/to/selected-session.jsonl --from codex-session --out "$HOME/private-atif/review-codex"
atif-evals review "$HOME/private-atif/review-codex" --data "$HOME/private-atif/codex-labels"
```

The output filenames and original trajectory IDs let you locate the candidate
step in the review UI. Use a private directory for normalized traces and labels;
these contain raw trace data. Harbor jobs are directories; normalize them
explicitly with `atif-evals convert /path/to/job --from harbor-job --out /private/atif`
before running `diagnose /private/atif`.

**Your own mixed-harness traces in one report:** keep a private directory outside any Git
checkout, with one normalized ATIF folder per source. For vendor logs use
ATIF-evals' `convert` (see [supported adapters](https://github.com/dramdass/atif-evals#audit-your-own-runs)).
For example, in an environment with ATIF-evals v0.1.12 installed:

```sh
umask 077
mkdir -p "$HOME/private-atif/openai" "$HOME/private-atif/codex"
atif-evals convert /path/to/chat.jsonl --from openai-chat --out "$HOME/private-atif/openai"
atif-evals convert /path/to/codex-session.jsonl --from codex-session --out "$HOME/private-atif/codex"
python -m atif_analytics diagnose "$HOME/private-atif/openai" "$HOME/private-atif/codex"
```

Use distinct trajectory IDs across selected folders; duplicate or missing IDs
and malformed trajectories fail closed rather than guessing. No recursive
discovery or active collector config is used. Files should come from an
authorized, representative selection. The default JSON emits only closed labels,
counts and suggested review steps (no IDs, timestamps, paths or messages).
Prioritize capture coverage first: compare observable inputs to all inputs,
then verification-marker windows only against observed evidence-marker inputs.
It is a local diagnostic report, not a public privacy-qualified snapshot.

To inspect individual candidate turns, explicitly request a new private queue:

```sh
python -m atif_analytics diagnose "$HOME/private-atif/openai" \
  --private-queue "$HOME/private-atif/review-queue.json" --queue-limit 10
atif-evals review "$HOME/private-atif/openai" --data "$HOME/private-atif/labels"
```

The queue is mode 0600, includes only original trajectory and step IDs, and
is capped per nonexclusive slice. It is a deterministic inspection shortlist,
not a random population sample; never commit it. In the local review app, use
those IDs to inspect and independently label failure modes. Then use ATIF-evals
`check`, `build` and `calibrate` on those labels to assess a scorer; do not
treat a review slice as ground truth. Full capture can still be incomplete at
the recorded boundary.

## Review and calibrate

The ATIF-evals v0.1.12 integration scores independent topic labels,
separate from outcome benchmarks. The analytics export works independently;
the review and scoring commands require the updated ATIF-evals checkout.

```sh
python -m atif_analytics review-bundle --config ~/.config/atif-analytics/config.json \
  --out ~/.local/state/atif-analytics/topic-review --representative 40 --diagnostic 20
atif-evals classify-review ~/.local/state/atif-analytics/topic-review
atif-evals classify-score ~/.local/state/atif-analytics/topic-review --split test
```

The exporter samples eligible input ordinals uniformly by seeded hash. A
separate diagnostic cohort emphasizes ambiguous and model-adjudicated inputs.
Session group IDs keep review windows from the same session in one split.
The local review UI hides predictions until labels have been assigned.

Review bundles contain bounded human and assistant prose for context, with
tool arguments and observations omitted. They stay in the private state
directory. The manifest records the prediction and resolution method.
The scoring command reports coverage, accuracy, selective accuracy, class
confusion and session-resampled intervals per cohort and split.

Refresh caches produced by an older fingerprint or classifier contract before exporting.
The exporter rechecks each selected source before and after replay.
The [synthetic audit](examples/synthetic-topic-audit.json) provides standalone
examples for checking residual classification behavior, but evaluation on
the actual corpus requires independent labels.

## Publish

Configure `"publish":{"repo":"your-login/atif-analytics","user":"your-login"}`
(optionally adding `"branch":"data"` to publish to a dedicated data branch
instead of the repository's default branch) in the private config. The
collector checks the authenticated personal account, validates the branch name,
and validates the complete public snapshot before updating the fixed data files.

```sh
python -m atif_analytics refresh --config ~/.config/atif-analytics/config.json --publish
```

The scheduled refresh runs optional semantic analysis after the standard
aggregate scan. When `semantic.publish_paired` is explicitly enabled, the
lexical public snapshot, semantic snapshot, flow snapshot and any enabled
project companion publish together in one atomic Git commit; refreshes where
only coverage file counts changed (such as zero-input sessions) retain the
existing public snapshot without creating a no-op commit. First run locally
without `--publish`; review the aggregate pair and coverage before enabling it.
The `publish` and `semantic-refresh --publish` commands refuse to update one file
when its companions are already published on that branch.
Incomplete, changed-source or smaller-corpus scans retain the previous pair.
A private staging cache permits resumption without replacing the last known
complete pair. Use launchd, a systemd timer or cron to schedule refreshes.

Test fixtures and example review data are synthetic. Keep private configs,
transcripts, model embeddings and review windows out of Git.


### Aggregate integrity review

The scanner fingerprints the nested converter inputs of Harbor job directories,
rechecks the source census at the end of each scan, and retains the last good
lexical snapshot on partial, failed, empty or shrinking scans. A candidate can
be reviewed locally. Changed fingerprint contracts invalidate old scanner caches.
Per-project attribution and intervention partitions additionally require at
least the configured number of **distinct sessions** in every nonempty bin;
a single long session cannot lift a rare bin above the floor. Null breakdowns
mean withheld, not zero. New disclosures and lower floors require explicit
review; repeated-publication checks are conservative heuristics, not differential
privacy. Once a named-project companion exists, the publisher refuses to advance
only the semantic/flow pair. An explicit migration of public project IDs requires
review of the whole companion and matching consumer; existing Git history is
not rewritten.

Offline regression: `python -m unittest discover -s tests`. The tests use
synthetic traces and mocked GitHub operations only, never real user logs.


The version-2 privacy marker is exactly
`{"min_sessions": 5, "partition_support": "distinct-sessions-v1"}` (the
integer floor may be larger). Legacy v1 can be validated with
`allow_legacy=True` for migration/readback only, but is not accepted for new
publication. Consumers must hide nested details from v1, whose input-count floor
did not establish distinct-session support. A v2 marker indicates collector
policy, not independent proof of private session membership. A migration from
legacy IDs to public-neutral IDs requires explicit review; source aliases and
workspace mappings remain private and historical public Git commits remain intact.


## Diagnose independent decision receipts

Use the [ATIF-evals v0.1.12 decision receipt fixture](https://github.com/dramdass/atif-evals/tree/v0.1.12/examples/decision-receipts)
with its locked environment. From an Analytics checkout:

```sh
git clone --branch v0.1.12 https://github.com/dramdass/atif-evals ../atif-evals-v0.1.12
uv --directory ../atif-evals-v0.1.12 sync --locked --python 3.13.13
fixture=../atif-evals-v0.1.12/examples/decision-receipts
../atif-evals-v0.1.12/.venv/bin/python -m atif_analytics diagnose-receipts "$fixture/traces" \
  --receipts "$fixture/verifier-receipts.json" \
  --receipt-sha256 "$(cat "$fixture/expected-receipt-sha256.txt")"
```

The closed report matches the Evals join: two matched synthetic decisions, one
passed, one failed, zero complete trajectories eligible. The receipt-file hash
must come from a trusted independent verifier; hashes establish content binding,
not authenticity. This command calls the Evals join directly, never infers
outcomes from agent messages and does not read collector configuration or
publish a snapshot. The outcome-only report is distinct from collaboration
response windows and semantic analytics. Use only reviewed aggregates.
