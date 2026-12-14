"""Clean replay in an isolated directory. Existing reference results are preserved."""
from pathlib import Path
import shutil, subprocess, sys
root=Path(__file__).resolve().parent; dest=root/'replay';
if dest.exists():raise SystemExit('Replay directory exists. Rename it before starting another independent replay.')
dest.mkdir();shutil.copytree(root/'inputs',dest/'inputs');
for f in ['cox_core.py','extension.py','audit.py','calibration.py','make_figures.py','supplemental_audit.py']:shutil.copy2(root/f,dest/f)
for f in ['extension.py','audit.py','calibration.py','make_figures.py','supplemental_audit.py']:subprocess.run([sys.executable,str(dest/f)],cwd=dest,check=True)
print('Replay complete. Compare replay/results with results; original archive not overwritten.')
