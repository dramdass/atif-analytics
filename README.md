# ATIF Analytics

**Local-first analytics for human–AI collaboration.** Understand the topics you spend time on, the directions and constraints you give agents, and explicit experimental controls. The normalized interchange format is [ATIF](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md). The [interactive demo](https://dramdass.com/chat-analytics/) is an aggregate snapshot.

```mermaid
flowchart LR
  A[Claude · Codex · Pi] --> N[atif-evals converters]
  G[Gemini CLI] --> H[Harbor adapter]
  AG[Antigravity transcript] --> P[ATIF projection]
  O[OpenInference OTLP] --> N
  N --> C[Canonical ATIF]
  H --> C
  P --> C
  AT[Existing ATIF] --> C
  C --> L[Local classification and incremental cache]
  L --> V[Strict aggregate schema]
  V --> S[Public JSON snapshot]
  S --> W[Website visualization]
```

The analysis process runs on the machine that owns the transcripts. The public snapshot contains only a bounded schema of counts, dates, controlled harness/topic labels and coverage; no raw messages, tool arguments, paths, session IDs or hashes. The publisher checks the repository owner and explicit authenticated GitHub account before updating one file.

## Run on existing ATIF

Python 3.11+; no dependencies for direct ATIF and the analytics engine.

```sh
python -m atif_analytics analyze ./atif --harness ATIF
python -m unittest discover -s tests -v
```

## Adapters

| Input | Adapter | Status |
|---|---|---|
| ATIF v1.x | `atif` | Direct canonical input |
| Claude history index | `claude-history` | User-only fallback for missing retained transcripts |
| Claude Code | `claude-session`, `claude-stream` | Existing atif-evals converter |
| Codex | `codex-session` | Existing atif-evals converter |
| Pi | `pi-session` | Existing atif-evals converter |
| Gemini CLI JSON/JSONL | `gemini-session` | Harbor Gemini converter (optional pinned dependency) |
| Antigravity | `antigravity-transcript` | Documented transcript.jsonl projection; USER_EXPLICIT/USER_INPUT, not proprietary DB reverse engineering |
| OpenInference OTLP JSON | `otel` | Existing atif-evals converter; trace-level coverage depends on instrumentation |
| OpenAI chat, Inspect, Harbor job | `openai-chat`, `inspect-log`, `harbor-job` | Existing atif-evals converters, explicit opt-in |

For Google Antigravity SDK use its [documented OpenTelemetry hooks](https://antigravity.google/docs/sdk/lifecycle/), or its [documented transcript path/hooks](https://antigravity.google/docs/hooks/). For Gemini CLI see [local OpenTelemetry](https://geminicli.com/docs/cli/telemetry/). Only OpenInference-shaped JSON spans with message attributes can reconstruct human inputs; counts are incomplete when prompts are not recorded. Do not enable remote prompt telemetry just for analytics. Antigravity transcript support uses a minimal ATIF message projection; a full exported ATIF/OTLP trace is preferred. No Gemini or Antigravity usage is inferred from installation alone. Antigravity's documented transcripts distinguish USER_EXPLICIT from model/system steps.

Install [atif-evals](https://github.com/dramdass/atif-evals) v0.1.1 with its pinned Harbor dependency in the environment you run the adapter from:

```sh
uv run --with 'atif-evals @ git+https://github.com/dramdass/atif-evals@v0.1.1' python -m atif_analytics refresh --config ~/.config/atif-analytics/config.json
```

Copy and edit the [example configuration](examples/config.example.json) outside the repository. Paths are explicit and opt-in. In the example, Claude transcripts are restricted to session IDs present in the local interactive history index and Codex files to human-facing source types. The optional Claude history adapter projects recorded human display inputs into user-only ATIF. It ignores paste bodies and groups by stable session ID. When a full trajectory exists, it takes precedence; unindexed SDK sessions remain excluded. The public snapshot reports history-only coverage separately, because missing assistant responses and tool traces cannot be recovered. Only use your own permitted human-conversation logs; don't add benchmark runs, tool traces from other users, duplicated exports or unapproved employer data. Use one canonical export per logical session; distinct source IDs cannot in general be cross-correlated. `refresh` caps per-batch input bytes and files, caches local aggregate records (not text), excludes failed/oversized sources, and reports pending backfill. Existing canonical ATIF can be supplied directly. Raw converted files are temporary.

## Publishing

After inspecting the aggregate file, initialize `data/public-snapshot.json` in **your** repository; add `"publish":{"repo":"your-login/atif-analytics","user":"your-login"}` to your private config and run:

```sh
python -m atif_analytics refresh --config ~/.config/atif-analytics/config.json --publish
```

`gh` must already be authenticated to the explicitly selected personal account. The publisher uses a validated snapshot only; no conversation data or local configuration is committed. A local scheduler (e.g. launchd, systemd timer, cron) may invoke the same command periodically. No paid model calls are needed. Keep data private unless you deliberately publish it.

## Measurement

- Topic labels use broad deterministic keyword rules plus conservative nearby-turn context within a session. Mixed and unresolved remain explicit.
- Steering categories are exclusive lexical heuristics. They are not quality or causality scores. The strict control screen counts explicit experimental-method markers separately.
- The runner deduplicates by harness and stable trajectory/session identifier, retaining the most complete seen export, with a full Claude trajectory preferred over its history-only projection. Multiple representations of the same session with unrelated IDs are not safely deduplicable.
- A source may omit turns, timestamps, user identities, or full context. Public snapshot coverage should be read with those limits. Dates describe records with parseable timestamps, not guaranteed corpus boundaries.
- Use separate archived snapshots for different collection methods instead of claiming a comparable longitudinal trend.

Test fixtures are synthetic. Never commit production trajectories, source paths, credentials or private conversation text.

## Semantic collaboration analysis (optional)

The semantic module separates writing and communication, product strategy, career and portfolio, and personal logistics; the original rule-only study retains its historic coarse taxonomy. It combines deterministic topic cues with local BGE
embeddings and conservative within-session context. It measures eight
exclusive user intent categories, including hypotheses, experiment design,
corrections, architectural decisions and implementation requests.

Install the optional `semantic` dependencies in a local Python environment
and pre-cache `BAAI/bge-small-en-v1.5` at revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Configure its Python executable
under `semantic.python` in the private config, then enable the module. The
model worker enforces offline mode and does not save embeddings or prompts.
MPS is used when available, otherwise CPU. It receives text over local pipes.

```sh
python -m atif_analytics semantic-refresh --config ~/.config/atif-analytics/config.json
```

The scheduled `refresh` command runs this optional module after the standard
aggregate refresh; `--publish` updates `data/semantic-snapshot.json` only
when the scan is complete. The semantic cache stores only per-session
counts and private hashed identities. Partial scans are resumable. Tests
use synthetic trajectories and a fake embedding scorer, no model download.

Topic categories use rule cues or the mean of the highest two cosine
similarities to fixed semantic anchors. Low-margin classifications abstain.
A second embedding pass uses neighboring human turns and prior agent prose (never tool arguments or observations), supplemented by public project-name cues and coherent local/session-level labels. Terse follow-ups may inherit nearby subjects. Interdisciplinary sessions are marked mixed when two topics have substantial support. Standalone greetings, status and approvals without subject context are marked coordination rather than assigned an invented technical topic. Context-attributed topics remain explicitly counted. For residual ambiguous inputs, an optional offline MLX worker uses the locally cached Qwen3-4B-Instruct-2507-4bit model (revision `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`) to choose a closed topic label twice with permuted options. Only consensus is accepted, and these inputs are counted separately as model-adjudicated. Disagreement, unsupported output or insufficient evidence remains unresolved. This is not calibrated confidence. Configure `semantic.residual.python` and `semantic.residual.model_path` to an installed `mlx-lm` environment and local model directory; no download or network calls occur at runtime. Intent categories use explicit markers first,
then confidence-filtered embedding similarities. Explicit approvals and continuations are separate from substantive interventions. These thresholds are
heuristics; they are not calibrated to human judgments on this corpus.

For each intervention, the next recorded agent turns before the next human
input determine whether tool activity, a response without tools, or no
response appears. Verification-like tool invocations are a subset of tool
activity. They do not establish test success. History-only trajectories are
separate from cases with an observed response window. Counts indicate
observable follow-through, not acceptance, originality, outcome quality, or
the causal value of an individual prompt. The website shows the denominators
and the unresolved topic fraction.

The formal-methods screen counts explicit references to model checking, TLA+, temporal logic, proof obligations and related methods. A recorded model-checking tool invocation is separate from generic testing and does not prove the checker passed. The metric counts prompts and sessions, not unique proofs.

No model API, telemetry, or raw text is sent to a remote service.
