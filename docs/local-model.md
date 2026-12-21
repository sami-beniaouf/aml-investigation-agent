# Local model selection

The agent runs on a local open-weight model. The target is one investigation in under about one
minute on the development machine: NVIDIA RTX 3070 Ti Laptop GPU with 8 GB of memory, 16 GB of RAM,
NVMe SSD.

## Method

`scripts/benchmark_local_models.py` replays one artificial fan-in case with canned tool results.
The model calls up to four tools, then fills a report constrained by a JSON schema. Temperature is
0 and the context window is 16,384 tokens. A warm-up run is excluded.

The Qwen3.5 models are served by Ollama 0.40.25, quantised to 4 bits. Qwen4 35B is served by
llama.cpp b13579, quantised to 2 bits (`UD-IQ2_XXS`, published by Unsloth).

```
uv run python scripts/benchmark_local_models.py qwen3.5:9b --think
uv run python scripts/benchmark_local_models.py qwen4:35b-a3b-iq2_xxs --llama-server
```

## Results

Measured on 2026-12-21.

| Model | Reasoning | Runs | Median duration | Tokens/s | Generated tokens | Typology (expected: fan_in) | Exact citations |
|---|---|---|---|---|---|---|---|
| qwen3.5:4b | off | 3 | 17.6 s | 96 | 1,539 | fan_in | 8 / 10 |
| qwen3.5:4b | on | 1 | 50.3 s | 82 | 3,974 | structuring | 5 / 5 |
| qwen3.5:9b | off | 3 | 34.6 s | 38 | 1,286 | structuring | 8 / 8 |
| qwen3.5:9b, 100 % on GPU | on | 1 | 48.9 s | 52 | 2,419 | fan_in | 6 / 6 |
| qwen3.5:9b, 83 % on GPU | on | 3 | 71.5 s | 34 | 2,370 | fan_in | 6 / 7 |
| **qwen4 35B, 2 bits** | **off** | **3** | **42.3 s** | **36** | **1,368** | **fan_in** | **7 / 7** |
| qwen4 35B, 2 bits | on | 3 | 181.2 s | 34 | 5,568 | fan_in | 5 / 5 |

Every configuration called all four tools without an invalid call and returned a report that
could be parsed. A citation is exact when its transaction exists and its amount matches.

## Running a 35B model on 8 GB of GPU memory

Qwen4 35B is a mixture of experts: about 3B of its 35B parameters are used for each token. Its files
split into two parts:

- 11.9 GB of weights, shared between GPU memory and RAM. The experts change with every token, so
  this part has to stay in memory.
- 11.5 GB of n-gram embeddings, read from the SSD on demand (`--lazy-mode on`).

The 4-bit version needs about 24 GB for the first part, more than this machine has. The placement of
the experts matters as much as the size: the automatic expert cache (`--moe-cache-fit`) gave a median
of 69.4 s without reasoning, against 42.3 s for the fixed placement below.

```
llama-server -m Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --host 127.0.0.1 --port 8080 \
  -c 16384 -np 1 --jinja --lazy-mode on --fit on --fit-target 512 -ub 1024 -b 1024 -t 14
```

## Decision

Qwen4 35B at 2 bits without reasoning is the leading candidate: it is the largest model tested, stays
under one minute, and combines the expected typology with exact citations. `qwen3.5:9b` with
reasoning remains the alternative, with a smaller memory footprint and a simpler setup. Both are
compared on real alerts in the evaluation phase, which settles the choice.

## Limitations

- One artificial case cannot rank models on quality. Repeated runs at temperature 0 return nearly
  the same answer, so they mostly measure timing.
- Compression to 2 bits degrades a model, and its effect on harder cases is not measured here.
- Qwen4 35B leaves about 1 GB of RAM free with a browser open. Running the API, the review
  interface and Docker next to it may not be possible on this machine.
- The share of `qwen3.5:9b` held on the GPU varied between 83 % and 100 % across loads, which moves
  its duration from 49 s to 72 s.
- Repeated prompts benefit from the prompt cache, and real investigations may need more tool calls
  or longer results.
- The first run after loading a model is slower: 70 s for `qwen3.5:4b` in an initial trial.
