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
