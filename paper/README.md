# Build and read the paper

[Read the PDF](main.pdf) · [GitHub edition](../PAPER.md) · [Source](main.tex)

The LaTeX article is self-contained apart from the four vector figure files in this folder. References are in the manuscript. The PNG versions in [figures](../figures/) are for the Markdown pages.

## Rebuild from the repository root

Use Python 3.11 for the following commands.

```sh
python -m pip install -r requirements.txt
python -B scripts/figures.py
python -B scripts/check_paper.py
```

To typeset with Tectonic, run `tectonic paper/main.tex` from the root. Alternatively use a full TeX Live installation and run `pdflatex main.tex` twice inside the paper directory. A first-time TeX setup may download packages. The included PDF was built with Tectonic. Exact font metrics and file metadata can vary.

## Package the source

From the root run `python -B scripts/package_tex.py`. The resulting `arxiv-source.zip` contains only the manuscript and the four PDF figures. The compiled article, logs, desktop results and repository files belong outside that archive. Inspect the platform-generated PDF before submitting.
