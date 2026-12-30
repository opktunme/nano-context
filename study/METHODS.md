# What the comparisons isolate

The model is Mistral's NemoChonk-Nano-95B-A7B-Preview at revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`. The serving image is `lmsysorg/sglang@sha256:ecabd4554328f24f7651a148ef45482c1d63f16ddf07c21cc2ca6a58d4904a2d`. No model weights were trained. Nano already combines recurrent layers and sparse attention. It retains its trained token indexer. Direct changes inference in two places.

1. A compressed host archive stores the source as text. For each new query a CPU ranker chooses passages using term weights, semantic neighbors and the structure of conversation turns. The model reads a fresh prompt made from the retained material in source order. It recomputes the retained tokens with their new context and positions. Text left in the archive can be selected later. An omitted passage can still cost the current answer.
2. The GPU stores the selected prompt and new output in 64-position pages. Protected pages keep FP8 keys and values. Other pages store 4-bit values with group metadata. The attention kernel reads the needed entries directly, decoding them during the operation. The sparse index, recurrent state and output generation remain. The experiment does not keep a low-bit entry for every original token.

## Comparisons

| Reader | Input | Attention storage | Interpretation |
|---|---|---|---|
| Stock | Full source | Native FP8 | Full baseline |
| Matched | Same initial selected text as Direct | Native FP8 | Measures selection and formatting with a native backend |
| Direct | Selected text | Ranked mixed precision | Complete approach |
| Equal | Reselect under Direct's initial byte ceiling | Native FP8 | Tests a simpler option at a similar initial budget |
| Shuffle | Same text as Direct | Same precision counts with shuffled interior page protection | Tests the additional value of ranking pages |
| Reserve | Select to leave room for all 8,192 answer tokens under a 10× target at 1M | Native FP8 | Tests a strict budget without a custom kernel |

Uniform and recent page selection, all FP8 through the custom kernel, all 4-bit, and same-GPU and other-GPU repeats are on smaller subsets. No reader has been given the prior outputs of another reader. In the separate growing chats, the shared conversation deliberately includes the driving reader's previous replies.

Comparing Stock and Direct tests the complete system. It conflates passage selection, formatting, positional changes, cache precision, numerical implementation and server differences. Matched isolates the input from the mixed kernel. Equal may leave some room unused. The same-length FP8 estimate in packing.csv holds the observed Direct reply length fixed. It is a storage calculation only. For an actual FP8 output use Matched.

## Operating conditions

The two temporary hosts each had eight B300 GPUs, one replica per GPU. Main runs used high reasoning effort, temperature zero, seed 42, up to 8,192 output tokens including reasoning, one active generation per GPU and a cache flush between requests. Stock used the original 1,048,576-position server. The smaller servers were configured for 104,448 positions including output. The stock server retained its larger pool and concurrency settings. Peak board allocation depends on these different reservations. Never extrapolate a one-slot saving into a total VRAM ratio.

Displayed MB and GB are decimal. Peak board GiB uses binary units. The primary active memory total includes occupied pages, KV and scales, learned sparse indices, one recurrent state, routing, split workspace and any host text archive. Empty slots, shared retrieval vectors, transient CPU working memory, weights and general runtime costs are separate. Two endpoints are checked per task. A 10× pass compares stock and reader at both prompt and completion, each with its own generated length. There is no continuous 10× guarantee at every intermediate token.

First-token timing can include hidden reasoning. The first visible token is recorded separately. The public prompt selection ran offline and its measured CPU time was added to the request time once. Initial archive construction, server loading, prefix flushing and judging are separate. A median of per-pair ratios can differ from the ratio of two medians. timing.csv uses a secondary decode comparison restricted to pairs where both generated at least 128 tokens. Throughput counts generated tokens after the first divided by the remaining service time. This subset depends on output lengths. It is descriptive. The system runs different answers and hardware timing still includes transport and runtime overhead. See memory_notes.md for the sampled power and GPU accounting.

## Study limits

The plans were frozen locally, with no public preregistration. The selected tasks are public and were known to the research project. No independent lab reproduced these measurements. Some histories are reformatted, notably MRCR as a selected transcript. In adapted LongMemEval, evidence labels were used to construct histories that fit. The ranker receives no labels. The judge uses the same model family, sees anonymized visible candidates, and grades identical answers for a question once. Its low-effort sampling is separate from the main decoding protocol. Scores on this subset have no official leaderboard status.

The controls measure end-task correctness, numerical consistency, throughput and occupied state. They cannot show that Nano has acquired new general reasoning ability. These measurements do not cover training, overflow, concurrent serving, persistent KV reuse or desktop speed. The two additional chat timelines check starting from empty. They are synthetic and have their own 2,048-token probe output budget.

See PLAN.md, benchmark.md, rolling.md, stats.md, evidence_notes.md, memory_notes.md and kernel_control.md for the definitions, frozen inputs, dataset links, inference settings and diagnostics.