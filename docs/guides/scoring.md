---
description: How preembed scores chunk quality from 0 to 1, tune it with ScoreConfig and presets, and add custom rules and scorers.
---

# Scoring

Every kept chunk gets a score from 0 to 1 and a list of warning labels (`Pipeline(score=False)` skips scoring, leaving `result.scored_chunks` empty). `preembed check` counts chunks below `--min-score` (default 0.5) as low quality.

The built-in score is

```text
length_weight * length + density_weight * density
  + duplicate_weight * duplicate + structure_weight * structure
  - warning penalties
```

clamped to [0, 1]. Warnings:

| Warning | When |
|---|---|
| `too_short` | fewer than `too_short_below` (20) words |
| `too_long` | more than `too_long_above` (900) words |
| `low_information_density` | density component below `low_density_threshold` (0.45), e.g. repetitive logs |
| `duplicate_likelihood` | the chunk's normalized text appears more than once in the scored set |
| `boilerplate` | at least `boilerplate_min_matches` (4) distinct boilerplate terms ("home", "login", "privacy policy", ...) |

```python
from preembed import score_chunks

score_chunks(["home login sign in contact privacy policy"])[0]
# Chunk(text='home login ...', tokens=7, score=0.41, warnings=['too_short', 'boilerplate'], ...)
```

`Chunk.tokens` is a whitespace word count unless a tokenizer is passed (`score_chunks(chunks, tokenizer=...)` or `Pipeline(tokenizer=...)`).

## `ScoreConfig`

`ScoreConfig` exposes the weights, thresholds, penalties, and boilerplate terms of the built-in scorer. The defaults reproduce the standard scores. Pass it as `Pipeline(score_config=...)` or `score_chunks(chunks, config=...)`. Invalid values raise `ValueError` (for example, all weights zero, or thresholds out of order).

```python
from dataclasses import replace
from preembed import Pipeline, ScoreConfig

config = ScoreConfig(length_weight=0.4, density_weight=0.2).with_extra_boilerplate(["subscribe"])
stricter = replace(ScoreConfig.code(), too_short_below=10)
result = Pipeline(score_config=config).run("docs/")
```

Weights are used as given, not normalized, so weights summing above 1 saturate. Length thresholds always count whitespace words.

### Presets

| Preset | CLI | Tuned for |
|---|---|---|
| `ScoreConfig.default()` | `--score-preset default` | general prose and docs |
| `ScoreConfig.code()` | `--score-preset code` | source code: short, symbol-heavy chunks are not penalized; license headers count as boilerplate instead of navigation words like `login` |
| `ScoreConfig.legal()` | `--score-preset legal` | contracts and policies: flags chunks with two or more disclaimer phrases ("all rights reserved", "not legal advice", ...) |
| `ScoreConfig.medical()` | `--score-preset medical` | clinical text: flags two or more disclaimer phrases ("not medical advice", "consult your doctor", ...) |

```python
from preembed import ScoreConfig, score_chunks

code = "def f(x):\n    return x + 1"
score_chunks([code])[0].warnings                          # ['too_short']
score_chunks([code], config=ScoreConfig.code())[0].warnings  # []
```

## Custom rules and scorers

Two process-wide hooks adjust scores without changing the built-in scorer:

```python
from preembed import register_score_rule, register_scorer

# Add weight (in [-1, 1], non-zero) to chunks matching a Rust regex, and label them.
register_score_rule(r"(?i)cookie policy", -0.3, warning="boilerplate")

# Blend in your own signal: str -> float in [0, 1].
@register_scorer("has_numbers", weight=0.15)
def has_numbers(text: str) -> float:
    return 1.0 if any(c.isdigit() for c in text) else 0.0
```

Custom scorers are blended with the built-in score, which keeps `1 - sum(weights)` of the total; weights summing above 1 are scaled down proportionally. A scorer that raises counts as 0.5 for that chunk. Score rules are applied after blending. `clear_score_rules()` and `clear_scorers()` remove them. Both apply to every `Pipeline` in the process and are not saved by `to_config()`.

## Filtering by score

```python
good = [chunk for chunk in result.scored_chunks if chunk.score is not None and chunk.score >= 0.5]
```

On the CLI, `preembed export --min-score 0.5` drops low-scoring chunks from the JSONL output.
