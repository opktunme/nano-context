# Audit the long-context study

This folder contains case-level scores and resource measurements for the Nano study, the analysis used to check them, and source for passage selection and mixed-precision attention. Start with the offline replay. It requires no GPU, model, network connection or cloud account.

## Recompute the main results

From this directory, run these commands with Python 3.10 or newer and NumPy. The release was tested with Python 3.11 and NumPy 1.26.4. Use ordinary Python with assertions enabled.

```sh
python -B replay.py
python -B test_schedule.py
```

The first command verifies [checksums](checksums.json), checks membership against the [sample](sample.json), then recreates the following tables in memory and compares the results with the saved values. The second runs CPU tests of page placement and a mock request switch covering all six precision policies. Neither command updates files.

| Question | Where to look |
|---|---|
| What scores and paired differences were observed? | [score_summary.csv](score_summary.csv) and [score_pairs.csv](score_pairs.csv) |
| Did the system keep the answers Stock got right while saving at least 10× at both endpoints? | [joint.csv](joint.csv) |
| How much memory did each condition use? | [memory_summary.csv](memory_summary.csv) and [resources.csv](resources.csv) |
| What would the same text and output length cost at FP8? | [packing.csv](packing.csv) |
| How does the result depend on the savings threshold? | [thresholds.csv](thresholds.csv) |
| Which errors coincided with a generation limit? | [limits.csv](limits.csv), [stock_losses.csv](stock_losses.csv) and [categories.csv](categories.csv) |
| Which MRCR targets survived selection? | [evidence_results.csv](evidence_results.csv) combines [case flags](evidence.csv) and grades |
| What were the latency and throughput trade-offs? | [timing.csv](timing.csv) |

**Example.** Filter [resources.csv](resources.csv) to `suite=public`, `bin=1000000`. The 257 Stock requests had a median end state of 5,244.54 MB. Direct had 418.52 MB. Equal, the FP8 selection control, had 409.66 MB. These measurements cover occupied per-request state including the retained source archive when applicable. The mixed reader's full verification pool reserved 554.55 MB before recurrent and host state. Unused capacity, model weights and transient retrieval work are outside the occupied-state number. See [memory accounting](memory_notes.md).

### Observation units

- Join [quality.csv](quality.csv) and [memory.csv](memory.csv) on the pair `id,arm`. Their 6,398 rows include repeats and controls. The main comparison covers 947 cases from 647 underlying questions. Another 100 short cases test implementation consistency.
- The suite keys are `ba` for BABILong, `mr` for eight-needle MRCR, `lb` for LongBench v2, `lm` for adapted LongMemEval M and `ctrl` for the short controls. MRCR uses mean prefix-checked similarity. The 0.99 threshold applies to secondary binary outcomes. The LongMemEval histories and judge differ from the original benchmark protocol.
- `bin` denotes a source-length group. Use `source_tokens` in memory.csv for the actual full input and `input_tokens` for the tokens seen by this reader. `arm=equal` is the native FP8 reader with reselection. `arm=matched` uses native FP8 on Direct's text. The auxiliary `arm=fp8` runs the custom kernel in FP8-only mode.
- Empty cells indicate measurements or controls that do not apply. The case-level files retain hashes and numeric outcomes. No benchmark prompts, model completions, scoring references, raw reasoning traces or infrastructure credentials are included.

The replay starts from recorded grades, byte components, evidence flags and timings. It cannot rerun the original hardware measurements, verify the literal target against a private transcript, or regrade an absent response. Repeatability flags, the [two chat trajectories](rolling.md), [pool measurements](pool.json) and [single-layer results](micro.json) are archived observations. Checksums detect changes to the distributed files without authenticating how the measurements were obtained.

## Source and controls

[rank.py](rank.py) ranks intact conversation turns or text segments. [prepare.py](prepare.py) implements the input caps, selected text, page priorities, and Equal and Reserve budgets. These modules accept a supplied source rather than using the benchmark loaders. The reader sees the current question. Text dropped from a request cannot participate in that request's attention.

To reuse the selector separately, provide your own Nano tokenizer file, install `tiktoken` and use [lexicon.py](lexicon.py) with the original gzipped GloVe word-vector input. The input has a header of 400,000 words by 100 dimensions and SHA-256 `4934d4708bf3d65f28fc984dbbfa18af9cbd2505d166a7258a1a957808559b43`. It is excluded from the repository. The script checks its digest and creates local `terms.npy` and `terms.txt` containing the first 80,000 eligible terms and their centered, normalized vectors. No model or tokenizer is needed for the audit.

```sh
python -B lexicon.py /path/to/glove-wiki-gigaword-100.gz
```

Call `prepare.build(row, src, enc)` with the following arguments.

- `row` supplies the fields in [sample.json](sample.json), including the source length estimate `n` and nominal `bin`.
- `src` supplies the text prefix `pre`, suffix `post` including the final query, the ranking query `q`, and either a document `doc` or a list `history` of role/content dictionaries.
- `enc` comes from `prepare.tokenizer(path_to_tekken_json)`. The result includes the Stock messages, the wide selection used by Direct and Matched, the Equal selection, and the Reserve selection in the largest bin.

[direct_kv.py](direct_kv.py) implements page selection and the Triton kernels. [patch.py](patch.py) checks a pinned SGLang source tree and can emit a unified diff to stdout. It never modifies the installation. [micro.py](micro.py) provides the separate GPU reference test. These are research components for the [specified backend](METHODS.md), with single-request scheduling, PyTorch, Triton and matching SGLang dependencies. A complete inference deployment would also need the original checkpoint, data adapters, model server configuration and per-request scheduler. The loader reads the current `priority.json` from `NANO_POLICY_DIR`, defaulting to this folder. A shared request file cannot safely serve concurrent clients.

### Further reading

[Study design](PLAN.md) · [Methods](METHODS.md) · [Datasets and sampling](benchmark.md) · [Grading and statistics](stats.md) · [Kernel controls](kernel_control.md) · [Evidence survival](evidence_notes.md)

The plan is a locally frozen design with operational details omitted from this copy. It was not publicly preregistered. The code here removes private data loaders, deployment tools and machine-specific directories. Analysis and CPU checks operate on the files in this folder.
