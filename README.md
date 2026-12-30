# Where the Memory Goes

**Context selection and mixed-precision attention on Mistral Nano**  
Omar Parvez Khan

[Archived release v1.0.0](https://github.com/opktunme/nano-context/releases/tag/v1.0.0) · [DOI 10.5281/zenodo.25785015](https://doi.org/10.5281/zenodo.25785015)

[Read the paper](PAPER.md) · [Download the PDF](paper/main.pdf) · [Inspect the methods](study/METHODS.md) · [Verify the data](study/README.md) · [Desktop experiment](desktop/README.md)

How much memory do we save by choosing what to read, and how much by storing it in fewer bits?

Across 257 cases near one million source tokens, the median occupied context state at completion fell from **5,245 MB to 419 MB** with Direct, a **92.0% reduction**. Keeping exactly the same selected text in native FP8 already brought it down to **525 MB**. A simpler FP8 reader that selected fewer tokens reached **410 MB**.

This is occupied state for one request, including the compressed host archive where used. Model weights, unused buffer capacity and transient host work are separate. The evidence supports a reduction in the working context. It does not show that a fully resident million-token cache fits in 419 MB.

![Median memory on a log scale and number of cases achieving tenfold reductions at the prompt and answer endpoints](figures/memory.png)

## Which answers survive?

The study covers 947 cases from 647 questions on a frozen [NemoChonk-Nano-95B-A7B-Preview checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). These are our measurements on public subsets, not leaderboard entries.

![Stock and three selected readers on BABILong, eight-needle MRCR, LongBench v2 and adapted LongMemEval M](figures/benchmarks.png)

Direct improved the average score on three tasks. **LongBench v2 fell from 62.73% to 53.42%.** No task met our target of retaining 95% of Stock's successes. The simpler Equal FP8 reader had higher aggregate point estimates than Direct on all four tasks. Only the BABILong difference had a paired interval excluding zero.

## What changes in the model?

| Configuration | Text seen by the model | Attention storage |
|---|---|---|
| Stock | Full input | Native FP8 |
| Direct | Query-selected text in source order | Mixed FP8 and packed four-bit pages |
| Matched FP8 | Exactly the text Direct saw | Native FP8 |
| Equal FP8 | Reselected within Direct's initial byte budget | Native FP8 |

The weights stay fixed. The [selector](study/rank.py) reads a compressed history and chooses passages. Nano recomputes those passages with new positions. The [Triton kernel](study/direct_kv.py) decodes packed rows when attention requests them. An omitted passage may be retrieved on another turn, but it cannot affect this answer.

## Check the measurements locally

Use Python 3.11 in a clean virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -B study/replay.py
python -B study/test_schedule.py
python -B desktop/verify.py
python -B scripts/check_paper.py
```

These checks use the recorded observations and run on CPU. Once the dependencies are installed they need no network access. The study replay checks file integrity, scoring summaries, paired bootstrap intervals, memory accounting and joint retention. The desktop script reconstructs the nine reported timing rows from 41 trials, including seven excluded warm-ups.

To rebuild the four plots and typeset the paper, see the [build instructions](paper/README.md).

## A separate test on a 16 GB GPU

With an optimized short-prompt decoder, allocating less space for context changed generation speed from 48.58 to 48.58 tokens/s while the expert limit stayed fixed. Letting the engine cache another 2.53 GB of expert weights raised it to **57.70 tokens/s**. We used short prompts under memory pressure equivalent to larger cache reservations. [See the controls and hardware details](desktop/README.md) before interpreting this result.

## Repository map

- [PAPER.md](PAPER.md) is the GitHub edition with results, interpretation and links to the data.
- [paper/](paper/) contains the full manuscript, LaTeX source and vector figures.
- [study/](study/) includes per-case measurements, technical source, evaluation design, statistical code and control experiments.
- [desktop/](desktop/) holds the local measurements, an offline verifier and a Vulkan source snapshot.
- [scripts/](scripts/) regenerates figures and checks the main reported numbers.
- [CITATION.cff](CITATION.cff) contains citation metadata.

## What can be reproduced?

The repository lets readers audit calculations and inspect the implementation. It omits model weights, original prompts, raw generations, private infrastructure and the full serving installation. It does not install or launch a Nano endpoint. Independent re-inference requires the original datasets, an appropriate runtime and separately obtained weights. See [study setup](study/README.md) and [benchmark sampling](study/benchmark.md).

If you replicate a result, please report the checkpoint, serving engine, source and selected lengths, input format, output limit, scoring rule and whether memory counts occupied or reserved bytes. A full-history comparison and a native FP8 selection control are especially useful.

## Reuse terms

- **Original software** is available under the [MIT License](LICENSE).
- **Paper, figures, explanatory text and original measurements** are available under [CC BY 4.0](LICENSE-RESEARCH.md). Please credit Omar Parvez Khan and indicate changes.
- Third-party material remains subject to its own terms.
