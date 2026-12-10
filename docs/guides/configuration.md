---
description: Save, load and share preembed pipeline settings between Python and the CLI with config files.
---

# Configuration

A `Pipeline` is a dataclass of settings (see the [field table](../reference/api.md#pipeline)). To reproduce a run, or to share settings between Python and the CLI, save them to a config file.

## From Python

```python
from preembed import Pipeline, ScoreConfig

pipeline = Pipeline(chunk_size=256, overlap=32, chunk_mode="semantic", score_config=ScoreConfig.code())
pipeline.save_config("pipeline.json")          # or .yaml / .yml

same = Pipeline.from_config("pipeline.json")   # also .yaml / .yml / .toml, or a dict
assert same == pipeline
```

- `to_config()` returns the settings as a plain dict with a `preembed_version` key; `save_config(path)` writes it as JSON or YAML, chosen by suffix. YAML needs PyYAML: `pip install "preembed[yaml]"`.
- `from_config()` accepts that dict or a `.json`, `.yaml`, `.yml`, or `.toml` file (TOML is read-only and needs Python 3.11+). `score_config` is a nested mapping of `ScoreConfig` fields.
- Unknown keys raise `ValueError`, in the pipeline settings and in `score_config`. A config saved by a different preembed version loads with a `UserWarning`, because output may differ.
- Functions and objects cannot be saved: a `tokenizer`, `keep` or `group` functions, and `readers` raise `ValueError` naming the field. `to_config(strict=False)` and `save_config(path, strict=False)` leave them out with a `UserWarning` instead; set them again after loading.
- Rules and scorers registered with `register_cleaner`, `register_score_rule`, or `register_scorer` are process-wide and not part of the config. While any are registered (and the pipeline cleans or scores), `to_config()` raises `ValueError`; `strict=False` saves the rest with a `UserWarning`. Register them again before loading.

```python
import warnings

from preembed import Pipeline

pipeline = Pipeline(keep=lambda doc: doc.modified)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    config = pipeline.to_config(strict=False)  # no "keep" key
```

### Functions in config files

In a config file, `keep` and `group` can name a function as `"FILE.py:FUNCTION"` or `"MODULE:FUNCTION"`. A relative `FILE.py` is found next to the config file, not in the current directory (`--keep`/`--group` flags stay relative to the current directory):

```json
{"chunk_size": 512, "keep": "policy.py:release", "group": "policy.py:page"}
```

!!! warning
    Loading such a config imports and runs that code. Only load configs you trust; see [Security](../security.md).

## From the command line

`preembed config dump` writes the settings that the pipeline flags select, as JSON to stdout or to a `.json` or `.yaml` file with `-o`:

```bash
preembed config dump --chunk-size 256 --chunk-mode semantic --score-preset code -o pipeline.json
```

`check`, `export`, and `compare` accept `--config FILE`. Flags given on the command line override the file:

```bash
preembed check docs/ --config pipeline.json
preembed check docs/ --config pipeline.json --chunk-size 128 --overlap 16
```

`config dump` cannot save `--tokenizer` or `--keep`/`--group` functions; write `"keep": "policy.py:release"` into the file by hand, or pass the flags with `--config`. `--config` and `config dump` are experimental (see [API stability](../API_STABILITY.md)).
