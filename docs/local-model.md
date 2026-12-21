# Local model selection

The agent runs on a local open-weight model served by Ollama. The target is one investigation in
under about one minute on the development machine: NVIDIA RTX 3070 Ti Laptop GPU with 8 GB of
memory, 16 GB of RAM, Ollama 0.40.25.

## Method

`scripts/benchmark_local_models.py` replays one artificial fan-in case with canned tool results.
The model calls up to four tools, then fills a report constrained by a JSON schema. Temperature is
0 and the context window is 16,384 tokens. A warm-up run is excluded.

```
uv run python scripts/benchmark_local_models.py qwen3.5:9b --think --runs 1
```

## Results

Measured on 2026-12-21, both models quantised to 4 bits by the Ollama library.

| Model | Reasoning | Runs | Median duration | Tokens/s | Generated tokens | On GPU | Typology (expected: fan_in) | Exact citations |
|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b | off | 3 | 17.6 s | 96 | 1,539 | 100 % | fan_in | 8 / 10 |
| qwen3.5:4b | on | 1 | 50.3 s | 82 | 3,974 | 100 % | structuring | 5 / 5 |
| qwen3.5:9b | off | 3 | 34.6 s | 38 | 1,286 | 83 % | structuring | 8 / 8 |
| qwen3.5:9b | on | 1 | 48.9 s | 52 | 2,419 | 100 % | fan_in | 6 / 6 |

Every configuration called all four tools without an invalid call and returned a report that
could be parsed. A citation is exact when its transaction exists and its amount matches.

## Decision

`qwen3.5:9b` with reasoning enabled is the primary model to test. It is the larger of the two
models, stays under one minute, and was the only configuration with both the expected typology and
exact citations. `qwen3.5:4b` without reasoning is the faster alternative.

## Limitations

- One artificial case cannot rank models on quality. Repeated runs at temperature 0 return the
  same answer, so they measure timing only. The comparison on real alerts belongs to the
  evaluation phase.
- Repeated prompts benefit from the Ollama prompt cache, and real investigations may need more
  tool calls or longer results. The margin below one minute is about 11 seconds.
- The share of the 9B model held on the GPU varied between 83 % and 100 % across loads. Partial
  offloading to the CPU lowers throughput.
- The first run after loading a model is slower: 70 s for `qwen3.5:4b` in an initial trial.
