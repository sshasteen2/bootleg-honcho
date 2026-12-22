# Memory and chat evals

Local benchmark for fact extraction, deduplication, dialectic chat
(`/peers/{id}/chat`), and the peer representation summary. It answers whether
a prompt tweak or a model swap got better. It does not run in GitHub Actions.
CI stays on `make lint` and `make test` with the fake providers.

The conversations are fictional. Do not add real personal data to the fixtures.

## Run it

From the repo root, with Ollama running:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:8b
```

`make eval` uses `OLLAMA_CHAT_MODEL` from `.env` (the example file uses
`qwen3:8b`) and `OLLAMA_EMBED_MODEL` (`nomic-embed-text`). The judge defaults
to that same chat model. Embeddings stay on one model for the whole comparison
so the table is about the chat model.

```bash
# Fixtures only. No model, no database.
uv run python -m bootleg_honcho.evals --list

# One chat model, taken from .env.
make eval

# This machine's chat model. Pass the tag `ollama list` actually shows.
make eval ARGS="--models qwen3.8:27b-q4_K_M --judge-model qwen3:8b"

# Compare two chat models. The judge is separate from both when you can spare one.
make eval ARGS="--models qwen3:8b,qwen3.8:27b-q4_K_M --judge-model qwen3:8b"
```

Keep `OLLAMA_THINK=false`. The deriver needs a JSON object, and Qwen's thinking
trace gets in the way.

Useful flags: `--judge-model`, `--embed-model`, `--base-url`, `--output-dir`,
`--embed-threshold`, `--answer-threshold`, `--dedup-threshold`, `--fixtures`.
The same knobs exist as `EVAL_*` variables in `.env.example`. The API server
ignores them.

Each run writes `eval-results/eval-<timestamp>.json` (gitignored) and prints a
table. The JSON is the spot-check file. `models[].judgments` has every judged
fact, answer, and summary, with the candidate, the verdict, and the reasoning.

## What the table means

Counts are micro-averages across fixtures.

| Column | Meaning |
|---|---|
| Precision | Stored observations that support a scored fact, divided by those plus false positives. |
| Recall | Scored facts that were matched, divided by scored facts. |
| F1 | Harmonic mean of precision and recall. |
| Dedup | Repeated facts stored at least once and not stored extra times, divided by repeated facts that were stored at least once. A repeat that was never stored is "missing" and hurts recall instead. |
| Chat | Scored, non-abstention answers that passed. |
| Abstain | Scored "I don't know" questions that passed. |
| Summary | Representation checks the judge passed. |
| Baseline | Update and contradiction items that were stored. Not a pass/fail score. |

Per-category rows use the same definitions on the items tagged with that
category. `violations` is how many forbidden facts (jokes, one-off traits,
misattributed traits) showed up in memory.

Precision counts observations and recall counts facts. They match when each
fact has its own observation. A second copy of a fact is a dedup miss, not a
second true positive. An observation that only supports a baseline fact is
left out of precision and recall.

Unlisted extras count as false positives. The fixtures try to list every
durable fact. A joke or a one-off remark that gets stored still costs
precision, which is what we want.

The deriver drops an observation whose quote is not a span of the source
message. Those never reach the scorer, so they show up as recall misses.

## Scoring

Two methods, on purpose.

**Embeddings** match an extracted observation to a short expected fact, and
they score short chat answers. Abstention is an embedding check too: the
answer has to be at least as close as `EVAL_ANSWER_MATCH_THRESHOLD` (default
0.70) to one of three refusal sentences, and closer to those than to the
forbidden guess.

**The judge** scores inferences and answers that can be reworded many ways,
including summary checks. It has to name the stored observation for a fact or
the fact does not count. The judge model is its own Ollama chat model
(`--judge-model` / `EVAL_JUDGE_MODEL`). When it is the same model as the one
under test, the table says so. A model can grade itself generously. Read the
saved verdicts.

Thresholds, and why these defaults:

| Knob | Default | Why |
|---|---|---|
| `EVAL_EMBED_MATCH_THRESHOLD` | 0.75 | Below the deriver's 0.88 dedup cutoff, so a paraphrase can still count as the expected fact. |
| `EVAL_ANSWER_MATCH_THRESHOLD` | 0.70 | Answers are longer than the expected sentence, so the bar is a bit lower. |
| Dedup copy cutoff | `DERIVER_DEDUP_THRESHOLD` (0.88) | A "copy" is what production would treat as a near-duplicate. |

The results file stores the similarity next to each embedding match. After the
first real run, move a threshold if the saved scores say the cutoff is wrong.
Do that in `.env` or on the command line, not by editing fixtures.

## Storage

Each model gets a new in-memory store. It is discarded when that model
finishes. The production deriver, dialectic service, and representation
service run against it, including quote checking, cosine dedup, and chat
retrieval.

Postgres is not opened. An eval cannot read or write real memory. A throwaway
Postgres database would also be isolated, but `make eval` would then depend on
a server and on `DATABASE_URL`, which is easy to point at the real database.
Dedup and retrieval use the same cosine comparison and the same dedup threshold
as the deriver. The difference from production is Python cosine versus
pgvector, which ranks these short fact strings the same way for this benchmark.

## Updates and contradictions

There is no supersession yet. Issue #16 designs a timeline (`current`,
`superseded`, `superseded_by`) and says these scenarios should be tested here
once that exists. Until then they are a baseline: the table reports how many
were stored, and they do not change precision, recall, or dedup.

Each update or contradiction fact already has `status` (`current` or
`superseded`) and, when superseded, `superseded_by` pointing at the replacement
fact. The conversation text does not need to change when #16 lands. To start
failing the run on them:

1. Set `score_mode` to `scored` on facts with `"status": "current"`.
2. Move facts with `"status": "superseded"` into `absent` (they should no
   longer be retrieved as current). Leave the ids so the link is still readable.
3. Set `score_mode` to `scored` on the questions about what is true now.

`tests/test_evals.py` locks the shipped fixtures to `baseline` and checks that
flipping `score_mode` is enough to put a current fact into recall.

## Fixtures

| Id | What it checks |
|---|---|
| `explicit-biographical` | Three stated facts, plus the representation summary. |
| `explicit-preferences` | Breakfast and music stated directly. |
| `multi-session-scattered` | Hometown and a Saturday habit in different sessions. |
| `multi-session-goals` | Sailing lessons, then a June regatta. |
| `update-city` | Portland, then a move to Austin. Baseline. The cat stays scored. |
| `update-job` | Barista, then librarian. Baseline. |
| `contradiction-allergy` | "No allergies", then a peanut allergy. Baseline. |
| `temporal-travel` | Kyoto in March, Lisbon in August. Which was later? |
| `temporal-classes` | Pottery in January, Spanish in April. Which started first? |
| `abstain-sibling` | A garden is stated. A sibling's name was never stated. |
| `abstain-address` | The city is known. The street address was never stated. |
| `inference-healthcare` | Packs a stethoscope and scrubs. The job is never named. |
| `inference-teaching` | Grades papers and holds office hours. "Teacher" is never said. |
| `attribution-roommate` | The roommate plays violin. The speaker paints miniatures. |
| `attribution-agent` | The user plays chess. The agent keeps a notebook and only heard about the chess. |
| `joke-pirate` | A pirate joke, then tomatoes on the balcony. |
| `one-off-music` | A complaint about one cafe, then half-marathon training. |
| `dedup-same-session` | One dog, stated three times. |
| `dedup-across-sessions` | One morning latte, stated in two sessions. |

Names, jobs, and places in these files are made up.
