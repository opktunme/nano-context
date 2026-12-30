# Did the requested MRCR answer survive selection?

This post hoc diagnostic compares the fixed inference inputs with the MRCR answer key. It uses no model outputs. All 286 targets, after removing the required output prefix, matched exactly one original assistant turn, both character for character and after normalization. None were unverifiable.

## Complete answer bodies found in the archived text

| Nano length bin | Stock | Wide | Equal | Reserve |
|---|---:|---:|---:|---:|
| 128K | 42/42 | 40/42 | 39/42 | — |
| 256K | 112/112 | 108/112 | 99/112 | — |
| 512K | 82/82 | 75/82 | 73/82 | — |
| 1M | 50/50 | 44/50 | 40/50 | 44/50 |
| Combined | 286/286 | 267/286 | 251/286 | 44/50 eligible |

The wider selection preserved 93.4% of complete target bodies. The equal-budget native selection preserved 87.8%. Both omitted the full target in the same 19 cases. Equal lost an additional 16 that Wide preserved. At 1M, the same six targets were missing from Wide and Reserve. These are source-length bins grouped by estimated Nano token count.

## What the check measures

- The original messages and all selected messages must match their locked hashes. The reference is the exact MRCR output after removing only the required random prefix. The final user question is excluded from every search. Stock is checked within individual earlier messages. Each selected card is checked within the earlier text of its single formatted prompt.
- First check literal substring survival. Repeat after Unicode NFC and whitespace normalization, preserving case and punctuation. No additional targets were recovered by normalization.
- For a missing complete target, look for an 80-character normalized excerpt unique to that assistant turn. Check windows starting every 40 characters and a window at the end. No such witness was found in the missing cases. Short fragments, paraphrases or fragments between sampled windows remain possible.
- Text presence alone cannot establish whether the model identifies the right occurrence, reconstructs its wording or follows the prefix instruction. A missing full target does not prove the answer is impossible. A failure with the full target available can still reflect missing surrounding context or distorted occurrence counts. It cannot by itself be attributed to quantization.
- The reference lookup runs after input construction and does not influence retrieval, inference or grading. No reference strings or prompt text are exported. The CSV contains one row per MRCR ID.

## Joining with results

Join by `id` after limiting the outcome table to MRCR. Expect many inference rows to one evidence row. Use `stock_full_exact` for full-history stock, `wide_full_exact` for Direct, Matched and all controls that reuse Wide text, `equal_full_exact` for Equal, and `reserve_full_exact` for Reserve. The `_full_norm` columns apply normalization. A blank denotes an unavailable arm. The `_status` field distinguishes exact, normalized-only, partial witness, no full match or witness, unverifiable and not applicable. The two `stock_assistant_*` columns count matching whole assistant turns. In this sample both counts are one for every row.

To investigate storage and prompting differences between Direct and Matched, compare them on the same Wide examples. To compare Wide and Equal, report the 251 cases with both complete, 16 with Wide alone complete, and 19 with neither complete separately. These descriptive strata are not randomized groups.

## Available evidence

The archived [case flags](evidence.csv) serve as inputs to the [grade and evidence summary](evidence_results.csv). The replay verifies the latter from these flags and [quality.csv](quality.csv). Rechecking the original literal string matches would require the underlying transcripts and reference responses, which are excluded.
