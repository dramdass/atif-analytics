# ATIF Analytics

ATIF Analytics measures topics, human interventions and recorded agent actions.
It uses [ATIF](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md)
as its input format and shares adapters and review tools with
[ATIF-evals](https://github.com/dramdass/atif-evals). The
[live atlas](https://dramdass.com/chat-analytics/) shows aggregate measurements.

```mermaid
flowchart LR
  H[Harness logs] --> E[ATIF-evals normalization]
  A[ATIF files] --> C[Local analytics]
  E --> C
  C --> S[Public aggregate]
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

For harness adapters, install ATIF-evals v0.1.2 and its pinned Harbor
dependency. The in-memory interface removes intermediate converted files.
The v0.1.1 conversion path remains compatible.

```sh
uv run --with 'atif-evals @ git+https://github.com/dramdass/atif-evals@v0.1.1' \
  python -m atif_analytics refresh --config ~/.config/atif-analytics/config.json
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
These rules and model thresholds need calibration against human labels.

For an intervention with a retained agent response window, the collector
counts tool activity, responses and verification-like calls before the next
human input. History-only and message-only captures have separate coverage.
A tool call does not prove success or causal contribution. Formal-method
markers count explicit references and recorded model-check invocations.

## Review and calibrate

The proposed ATIF-evals v0.1.2 integration scores independent topic labels,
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

Older caches can replay selected sessions to recover their turn indexes.
The exporter checks aggregate agreement before using those predictions.
The [synthetic audit](examples/synthetic-topic-audit.json) provides standalone
examples for checking residual classification behavior, but evaluation on
the actual corpus requires independent labels.

## Publish

Configure `"publish":{"repo":"your-login/atif-analytics","user":"your-login"}`
in the private config. The collector checks the authenticated personal
account and validates the complete public snapshot before updating the fixed
data files.

```sh
python -m atif_analytics refresh --config ~/.config/atif-analytics/config.json --publish
```

The scheduled refresh runs optional semantic analysis after the standard
aggregate scan. Incomplete semantic scans leave the prior public snapshot
in place. Use launchd, a systemd timer or cron to schedule refreshes.

Test fixtures and example review data are synthetic. Keep private configs,
transcripts, model embeddings and review windows out of Git.
