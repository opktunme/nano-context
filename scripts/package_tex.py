"""Build a minimal archive with the top-level TeX file and its four PDF figures."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys
root = Path(__file__).resolve().parents[1]
dst = Path(sys.argv[1]) if len(sys.argv) == 2 else root / "arxiv-source.zip"
names = ["main.tex","memory.pdf","benchmarks.pdf","retention.pdf","desktop.pdf"]
with ZipFile(dst, "w", compression=ZIP_DEFLATED) as z:
    for name in names:
        z.write(root / "paper" / name, name)
with ZipFile(dst) as z:
    assert z.namelist() == names and z.testzip() is None
print("Packaged LaTeX source and four PDF figures in",dst.name)
