# Nano sparse attention controls

The verification implementation starts from the frozen Direct kernel and two-file SGLang patch used in the previous internal study. It changes the schedule selector, adds sampled telemetry, permits a larger test pool for the FP8 control and explicitly blocks workspace restoration. The sparse indexer, K/V quantization math, attention arithmetic, 64-position page size, 32-row tiles, split reduction, original Direct selection rule and tail cap remain in place. No inference success or model quality is inferred from the CPU checks below.

## Controls

Each schedule consumes the same estimated length and descending list of page IDs from the same selected text. The cutoff is two pages before the end of the estimated full pages, bounded below by zero. Page zero and the tail from the cutoff are eligible for FP8. The rank-based path adds up to the ceiling of one quarter of the cutoff as protected interior pages. Only the earliest 512 eligible pages by position receive FP8.

| Policy | Protected pages |
|---|---|
| direct (default) | Original rank order, first page and tail |
| shuffle | Same count, anchors and tail, randomized interiors by ascending SHA-256 of decimal seed, slash, decimal page ID |
| recent | Same count, anchors and tail, latest interiors |
| uniform | Same count, anchors and tail, evenly spaced interior midpoints |
| fp8 | Every page, including generated tokens, through the custom gather |
| cold | Every page in grouped affine four-bit storage, including first page and generated tokens |

The shuffled control requires an integer seed. It shuffles placement after text selection. It leaves the words, their order and the precision count unchanged. Schedule comparisons hold exactly from the start of the protected tail through output at equal lengths. Audit actual occupied page counts if tokenizer differences place the end of the prompt before the estimated cutoff. Varying completion lengths may cause end-of-answer charges to differ.

Compare the custom FP8 control with the unpatched native FP8 backend on identical initial text to test implementation changes. Compare Direct with the shuffled, recent and uniform mixed paths to test priority assignment at the same initial capacity. Compare all-FP8 with all-cold only as storage and quality endpoints. These have different byte costs. A selection baseline trimmed to the same total bytes tests a separate question.

## Active and provisioned memory

With the default verification settings, every packed worker reserves full FP8 capacity for controls. Setting NANO_ALLOW_FULL_FP8=0 inside the inference container selects the prior capacity and rejects all-FP8 requests. The actual allocation must always be reported even when occupied pages are much smaller.

| Component at 106,560 addressable slots | Bytes |
|---|---:|
| Test K/V capacity at 104,448 physical positions across eight layers | 427,819,008 |
| Index across eight layers | 112,527,360 |
| Scales | 13,639,680 |
| Page addresses, slot tags, nine counters per layer, placeholders | 433,568 |
| Temporary split reduction for 16 heads | 131,584 |
| Total test pool plus split reduction | 554,551,200 |

The default test capacity adds 110,100,480 K/V bytes over the prior 317,718,528-byte K/V allocation. The two extra counters add another 64 bytes. These figures exclude the recurrent state, host metadata and archive, model, serving software and other runtime buffers. Read actual layout records on each worker before using these numbers. For active state, charge 5,280 bytes per native token and 3,744 per packed token across all eight layers, including scales and index, rounded up to complete pages. Add routing, serialized policy request including key and seed, split workspace, the common recurrent slot and archive separately. The mixed tile telemetry does not alter per-token charge.

## Verification record

The pinned patch checks SHA-256 on two SGLang files. It substitutes direct reads for native sparse and dense paths and removes the remaining gather and dequantization workspace call. Entering that workspace branch or a dense prefix fallback raises an exception. The patch also asserts the resulting source has no native gather, prefix dispatch, sparse prefill or FP8 store calls under the targeted function names. These source guards cover the pinned backend. They do not constitute independent hardware profiling or a trace of unrelated runtime allocations.

On a key change, the worker emits FUSION_COUNTS for the preceding request, then FUSION_REQUEST for the new request. Use unique keys and an extra unscored sentinel call after the last measured request on each GPU. Match producer and consumer logs by GPU and key. Confirm request policy, seed, cutoff, protected interiors, estimated length and tags_sha256. The digest covers 1,632 page-format flags in physical order, one byte each. Audit the final charged number of pages against those flags.

The seven original counters remain in counts for each of eight layers. Verify zero invalid records in sampled reads and all writes, written positions, last active position, read rows and positive store counts. The two new counters per layer are separate under mixed. The first counts tiles with both formats among sampled last-row unsplit reads. The second counts them among sampled last-row split reads. The two categories normally track multi-row prefill and single-row decoding respectively. A single-row prefill can use the split path too. Positive counts demonstrate actual mixed-format accesses within one tile. Zero counts only establish absence on those samples. Both all-FP8 and all-cold must report zero mixed tiles and zero sampled rows of the opposite format. A very short prompt can have no cold pages even if the policy is Direct.

## Local checks

Run `python -B test_schedule.py` in this directory. This extracts the actual scheduler from the kernel source and checks offsets, placement and mocked changes of request. It runs on a CPU with standard Python. With a copy of the exact backend source, `python -B patch.py /path/to/srt` checks the two input hashes and the modified source syntax in memory. The script does not change that installation. Neither check runs the GPU kernels. See [micro.json](micro.json) for recorded single-layer results.
