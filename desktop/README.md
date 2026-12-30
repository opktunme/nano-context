# Does more room for weights improve generation speed?

On one Radeon RX 6900 XT with 16 GB of VRAM, keeping more expert weights on the GPU improved **short-prompt generation**. The smaller context allocation alone changed little. These trials varied the memory reserved for long histories while repeating short inputs. They do not measure decoding after reading 512K or one million tokens.

## Recheck the table

From the repository root, use Python 3.10 or newer. The calculation uses only the standard library and runs offline.

```sh
python -B desktop/verify.py
```

The script checks six buffer layouts and 41 timing rows, excludes seven warm-ups, then reconstructs all nine rows of [summary.csv](summary.csv). It checks consistency between reported output digests, counters and flags. Full token streams are excluded. The script cannot independently verify prompt quality, correctness or hardware timings. The [Vulkan source snapshot](vulkan/README.md) includes a separate CPU test.

## Results

Each cell gives median generated tokens per second. Generation timing starts after the first output token and excludes loading, input selection and prefill. Compare entries within each column. The two decoders use different prompts, reservations and generation methods.

| Memory and expert configuration | Speculative decoder, 512K reservation | Single-token decoder, 1M reservation |
|---|---:|---:|
| Stock | 48.58 | 25.07 |
| Direct, original expert limit | 48.58 | 25.27 |
| Direct, larger expert pool | 57.70 | 31.56 |
| Equal FP8, original expert limit | — | 25.13 |
| Equal FP8, larger expert pool | 57.81 | 31.46 |

Direct gained **18.76%** with speculation and **24.89%** with single-token decoding when the expert limit increased *at the same Direct reservation*. Relative to Stock, the gains were 18.77% and 25.89%. These comparisons support an advantage from keeping more experts resident. The small differences between Equal FP8 and Direct give little basis for preferring either storage format for speed.

### Speculative decoder

The optimized XTLLM replay used three prompts of 27, 40 and 33 tokens. Each repetition generated 345 timed tokens in 143 verification passes, averaging 2.41 tokens per pass. A Vulkan allocation was written before measurement to create the memory pressure of each layout. The optimized path continued to read its ordinary short cache. The reported 512K refers to the 524,288-token source used to size these allocations.

The average main expert limit increased from 48 to 75 per layer, or 4.49 to 7.02 GB of expert storage. The draft limit stayed at 66. Each of the four settings ran once to warm up and four more times in interleaved order. Expert tags were cleared before each three-prompt sequence. All 20 sequences matched the saved reference at collection time. Runtime estimates of weight transfers fell from 371.9 to 282.0 MiB per generated token.

### Single-token decoder

The Vulkan port allocated and touched the real cache buffers corresponding to a one-million-token source. Every timing run used the same 128 input tokens and 28 timed generation steps. These positions all occupied FP8 pages. The seven runs per layout included one warm-up. Stock used 18 expert slots per layer for six measured runs. The two selected layouts alternated three measurements capped at 18 and three at 70. Both kept the full physical pool allocated even when only 18 slots were enabled. The layout order was Stock, Direct, Equal FP8.

The enabled expert capacity increased from 1.68 to 6.55 GB. The generation hit rate rose from 45.15% to 72.27%. Each trial also processed the same 96-token teacher-forced continuation with a separately reset expert cache. Its routing and prediction digests agreed across the trials. The forced timings are separate from generation and do not contribute to the table.

## Data guide

- [layouts.csv](layouts.csv) records the retained counts and the 64-position pages reserved for each source, including room for 128 reply tokens. These source lengths determine allocations only.
- [pyro.csv](pyro.csv) gives all optimized runs. Codes `s`, `f`, `d`, `e` mean Stock, capped Direct, expanded Direct, expanded Equal FP8. The `context` column counts the short cache once plus the extra reservation up to the projected long cache, index and scratch size.
- [capacity.csv](capacity.csv) gives all single-token runs. `cache_bytes` counts the KV payload, scales and learned index. It excludes scratch. The field `fixed_tps` describes the forced continuation. The field `policy=fixed` describes a cap on expert slots.
- [live.csv](live.csv) records separate integration probes on one synthetic fact placed in 4,096 and 32,768 source tokens. The longest Direct probe actually processed 2,385 tokens, enough to cross the learned top-2,048 selection boundary. No accuracy claim follows from this check.

All trials ran on the same desktop with a Ryzen 5 3600 and 96 GB of RAM. The host retained the model weights throughout. Each main expert slot stores 3,342,336 bytes across one of 28 expert layers. GB and MB use powers of 1,000. MiB uses powers of 1,024. Transfer estimates use counts of expert records and do not measure traffic at the PCIe bus. Cache reservations here and occupied state in the long-context study use different accounting.
