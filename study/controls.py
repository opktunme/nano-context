"""Recheck secondary summaries without writing to the study directory."""
import runpy
from pathlib import Path
import comparisons

def recheck(verify):
    def capture(filename, rows):
        # Match the CSV writer's treatment of optional fields.
        verify(rows, Path(filename).stem)
    old=comparisons.table
    comparisons.table=capture
    try:
        comparisons.build()
        for name in ('sensitivity.py', 'timing.py'):
            runpy.run_path(str(Path(__file__).parent/name),run_name='__main__')
    finally:
        comparisons.table=old
