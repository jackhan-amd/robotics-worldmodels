"""Run the unchanged publisher CLI with per-rank timeout diagnostics."""
from pathlib import Path
import faulthandler,os,sys,runpy
script=Path(sys.argv.pop(1)).resolve()
r=script.parents[3]
trace=(r/'outputs'/f'cosmos-stack-rank{os.environ.get("RANK","0")}.log').open('w')
faulthandler.enable(file=trace)
faulthandler.dump_traceback_later(180,repeat=True,file=trace)
try:
 runpy.run_path(str(script),run_name='__main__')
finally:
 faulthandler.cancel_dump_traceback_later()
