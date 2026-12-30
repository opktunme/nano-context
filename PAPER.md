# Where the Memory Goes

## Context selection and mixed-precision attention on Mistral Nano

**Omar Parvez Khan** · [Typeset paper](paper/main.pdf) · [LaTeX](paper/main.tex) · [Verification instructions](study/README.md)

### Abstract

When a model has access to a million tokens, must it keep all of them in attention memory? We tested a system that archives the original text, selects passages for each query and stores the selected tokens at two precisions. We call this system **Direct**. It uses the same Mistral Nano weights as the full-history reader.

On 257 cases in the nominal one-million-token range, median occupied context state at completion fell from 5,244.5 MB to 418.5 MB. Selection accounted for most of this reduction. Packing saved a further 19.7% at fixed selected lengths. On 947 long-context cases, Direct improved average scores on three tasks and lost 9.32 points on LongBench v2. A simpler native FP8 reader had higher aggregate point estimates on all four tasks than Direct at a comparable initial budget. This comparison separates three distinct questions about what the system remembers, what it stores, and how quickly it answers.

## 1. The question

Consider a customer who asks when a delivery was rescheduled. Keeping the relevant exchange together may help the model focus on the corrected date. If it selects only the first exchange, the old date can look perfectly convincing. The archive still contains the correction, but attention cannot use information missing from the current prompt.

Two measurements matter here. **Average score** tells us how often a reader succeeds across the panel. **Retention** asks whether it still solves the exact cases the original reader got right. Both matter when replacing a working system.

## 2. Four readers with the same weights

The [Nano checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) already combines recurrent updates and sparse attention. Its [learned indexer](https://www.sglang.io/blog/mistral-5-support) can choose up to 2,048 positions within its active history per query. We preserve that mechanism.

| Reader | Source treatment | Storage | Question answered |
|---|---|---|---|
| Stock | Send the full source | Native FP8 | What happens without selection? |
| Direct | Select passages and recompute | Mixed FP8 and four-bit pages | How does the complete system perform? |
| Matched FP8 | Replay exactly Direct’s selected prompt | Native FP8 | How much comes from changing the text alone? |
| Equal FP8 | Rerun selection with a comparable initial byte ceiling | Native FP8 | Could a simpler reader spend the same memory more effectively? |

### Choosing the text

The [ranker](study/rank.py) works on conversation turns or 320-token document records. It scores exact terms, adds downweighted semantic neighbors from [GloVe](https://aclanthology.org/D14-1162/), and uses session and adjacent-turn information. It favors coverage of query terms and can attach a question to its reply. The [prompt builder](study/prepare.py) restores source order and creates a fresh model input. Its target allowance grows from 9,500 tokens at 128K to 95,000 at 1M.

We keep the original text compressed on the host. On a later turn the system can select a different passage. Each request recomputes the chosen context. Selection can change position, formatting and meaning.

### Storing the chosen text

The [attention implementation](study/direct_kv.py) groups tokens into 64-position pages. It prioritizes the first page, a tail region and roughly one quarter of interior pages by relevance, with up to 512 FP8 pages. Remaining pages store four-bit codes and affine metadata. The kernel unpacks requested rows directly during attention. See the [page rules](study/kernel_control.md) for exact quotas and control policies.

| Bytes per position | Native page | Packed page |
|---|---:|---:|
| Key and value in one layer, including packing metadata | 512 | 320 |
| Scales and sparse index in one layer | 148 | 148 |
| Across all eight attention layers | 5,280 | 3,744 |

Even if **every** position used the smaller layout, 5,280 divided by 3,744 is only 1.41. This explains why the roughly twelvefold overall reduction cannot be attributed to quantization alone.

## 3. Experiment

We evaluated a [frozen panel](study/sample.json) of 947 cases from 647 questions. The model ran on two eight-GPU B300 hosts, with one request per GPU, high reasoning effort, greedy decoding, a fixed seed and a limit of 8,192 generated tokens including reasoning. The readers had the same source material. The selected readers constructed a different prompt from it. Prefix caches were flushed between requests.

| Dataset | Cases | Measurement and limits |
|---|---:|---|
| [BABILong](https://github.com/booydar/babilong) | 400 | QA1–10, ten examples each, repeated at four lengths. Accuracy using the original comparator. |
| [OpenAI MRCR](https://huggingface.co/datasets/openai/mrcr) | 286 | Eight similar passages. Mean prefix-checked text similarity on a 0–100 scale. |
| [LongBench v2](https://github.com/THUDM/LongBench) | 161 | Length-filtered zero-shot questions. Strict answer extraction. |
| [LongMemEval M](https://github.com/xiaowu0162/LongMemEval) | 100 | Adapted histories. In 93 cases the constructor preserved labeled evidence while shortening context. Separate Nano judge. |

The study used familiar public datasets. These scores apply to our documented subsets and have no official leaderboard status. The [sampling rules](study/benchmark.md), [original plan](study/PLAN.md) and [statistical method](study/stats.md) describe the scope. We sampled question IDs with replacement 10,000 times, keeping repeated lengths together. The intervals capture question sampling variability and exclude run-to-run instability.

## 4. Quality and retention

![Benchmark scores by reader on all four public subsets](figures/benchmarks.png)

| Task | Stock | Direct | Matched FP8 | Equal FP8 | Direct minus Stock, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| BABILong | 42.75 | 66.25 | 67.00 | 69.50 | +23.50 [18.50, 28.50] |
| Eight-needle MRCR | 22.98 | 51.86 | 54.13 | 53.59 | +28.88 [22.09, 35.48] |
| LongBench v2 | 62.73 | 53.42 | 52.80 | 55.90 | −9.32 [−17.39, −1.24] |
| Adapted LongMemEval M | 28.00 | 76.00 | 79.00 | 81.00 | +48.00 [37.00, 58.00] |

[Per-length results](study/score_summary.csv) · [Paired comparisons](study/score_pairs.csv)

Direct got 110 new BABILong answers right while losing 16 previously correct ones. On LongBench, 14 gains were offset by 29 losses. **No task met our 95% retention target.** The MRCR retention analysis uses a secondary threshold of 0.99 similarity. Its primary score stays continuous.

![Paired differences and the share of Stock successes retained on each task](figures/retention.png)

### Why did the reader fail?

- **Document reasoning.** Twenty of the 29 lost LongBench answers reached the output limit without a visible answer. Excluding such failures after seeing the results would bias the comparison. We counted them as failures.
- **Evidence selection.** The selected prompt contained the entire MRCR target in 267 cases. Direct reached 0.99 similarity on 139 of those and zero of the 19 omissions. A better selector could address the omissions. It would still leave 128 failures where the evidence was already present.
- **Grading sensitivity.** The BABILong comparator treats “none” as containing “one”. Distinguishing them raised Stock to 45.25% and Direct to 71.00%. We kept the original rule in the main table.
- **Repeatability.** Even with greedy decoding, 8 of 55 binary grades changed on a same-GPU repeat. Eleven changed on another GPU. Treat small effects cautiously.

[Evidence audit](study/evidence_notes.md) · [Stock losses](study/stock_losses.csv) · [Repeat measurements](study/repeat_summary.csv)

## 5. What the memory numbers count

We add the occupied cache pages, scales, sparse index, one recurrent state, routing, split workspace and compressed host archive where applicable. We round occupied positions up to pages and include the final generated token. We exclude model weights, unused buffer capacity, shared vectors, and transient ranking memory. The comparison sums device and host bytes. It measures active state for a request.

![Median occupied context memory and the proportion meeting a 10× target at both endpoints](figures/memory.png)

| Nominal source | Cases | Stock MB | Direct MB | Matched MB | Equal MB | Median paired gain | 10× at both endpoints |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128K | 201 | 744.8 | 82.6 | 90.5 | 79.5 | 10.04× | 107/201 |
| 256K | 277 | 1,367.6 | 132.6 | 153.2 | 126.8 | 10.17× | 153/277 |
| 512K | 212 | 2,691.6 | 220.2 | 269.8 | 217.0 | 12.04× | 203/212 |
| 1M | 257 | 5,244.5 | 418.5 | 524.9 | 409.7 | 12.56× | 257/257 |

The endpoints are the prompt and completion. These checks do not show continuous savings at every intermediate token. Medians of ratios can differ from ratios of medians.

The 1M group ranged from 728,974 to 1,018,766 tokens. In the 99 cases actually reaching one million, median state fell from 5,359.1 to 422.2 MB. Of these, 98 came from adapted LongMemEval. Only one was a LongBench case.

### What does packing buy?

At nominal 1M, Direct and Matched read a median 92,560 tokens. Equal read 71,226. Holding Direct’s input and observed output length fixed, the storage calculation gives a further 19.7% reduction from packing. At these same lengths, charging FP8 instead would leave 149 of 257 cases meeting 10× at both endpoints. The actual Matched run generated different answers and met the target in 156 cases.

The worker reserved 554.55 MB for the mixed-page test pool, including extra room for FP8 controls. Charging the entire reservation plus recurrent and supporting state against Stock’s occupied bytes gives a median ratio of 8.48× in the 1M group. That sensitivity check deliberately charges unused capacity to one side. A claim about total VRAM requires a different test.

[Memory accounting](study/memory_notes.md) · [Format-only estimate](study/packing.csv) · [Resource summaries](study/resources.csv)

## 6. Latency and hardware

On the 257 cases near 1M, median time to the first generated token fell from 40.20 seconds to 4.85 with Direct and 1.78 with Equal. This includes offline selection time added once. Reasoning can precede the first visible word. Median completion times were 42.12, 18.19 and 5.53 seconds respectively.

Direct finished sooner on 202 cases. Its median output was much longer. On the 154 pairs where each reader generated at least 128 tokens, median decode rate was 327 tokens/s for Stock and 229 for Direct. These are [distinct measurements](study/timing.csv). Sending less text can save time before generation even when each subsequent token costs more.

### Desktop experiment

![Two short-prompt timing tests at different cache reservations on a Radeon RX 6900 XT](figures/desktop.png)

In the optimized XTLLM replay, shrinking the context reservation while leaving expert capacity unchanged produced virtually identical speed. Increasing enabled expert weights from 4.49 to 7.02 GB raised median throughput from 48.58 to 57.70 tokens/s. Equal FP8 gave 57.81. The optimized decoder used the original short attention path and real memory allocations to represent a 512K source budget.

A separate single-token port allocated layouts for a one-million-token source and used the same short trace in all modes. Enabling more expert slots raised Direct from 25.27 to 31.56 tokens/s. **Neither desktop test processed a full long history.** See [the desktop protocol](desktop/README.md) and [timing rows](desktop/summary.csv).

## 7. Interpretation

Earlier work studies [query-aware prompt compression](https://arxiv.org/abs/2310.06839), [mixed-page attention](https://arxiv.org/abs/2608.23834), [token count versus precision](https://aclanthology.org/2025.findings-emnlp.429/) and [competition for device memory](https://arxiv.org/abs/2609.13537). Our contribution is a paired case study on this checkpoint that separates these effects.

For this workload, start with a strong native FP8 selection baseline. Consider packing when retaining more selected text at the same byte ceiling is valuable. Test whether that extra text actually improves the answers. We found no consistent quality advantage for ranking which interior pages get FP8 over shuffling the same number of protected pages.

The clearest next experiment is to separate missing evidence from output-budget failures on unseen long documents, preserving the full-history and equal-budget controls.

### Availability and disclosure

The [full paper](paper/main.pdf) includes the reference list, detailed protocol and results by length. The [study package](study/README.md) supports offline statistical replay. A fresh inference run needs separate model weights, benchmark data and a compatible serving environment. AI tools assisted with experimental design, implementation, execution, analysis, figures and writing under the author’s direction.
