"""Stage the reference harness outside this repository and optionally fetch sources."""
import argparse,json,os,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser()
 for key in ['work-root','models-root','data-root']:p.add_argument('--'+key,type=Path,required=True)
 p.add_argument('--fetch',action='store_true');a=p.parse_args()
 r,m,d=[x.resolve() for x in [a.work_root,a.models_root,a.data_root]]
 for path in [r,m,d]:
  if path==ROOT or path.is_relative_to(ROOT):raise ValueError('Runtime, models and data must be outside the source checkout')
  path.mkdir(parents=True,exist_ok=True)
 for name,target in [('models',m),('inputs',d)]:
  path=r/name
  if path.exists() or path.is_symlink():
   if not path.is_symlink() or path.resolve()!=target:raise ValueError('Existing storage link differs: '+name)
  else:path.symlink_to(target,target_is_directory=True)
 for name in ['outputs','cache','sources','envs','overlays','compat']:(r/name).mkdir(exist_ok=True)
 for source in (ROOT/'harness').iterdir():
  target=r/source.name
  if target.exists() and target.read_bytes()!=source.read_bytes():raise ValueError('Existing harness differs; select a fresh work root: '+source.name)
  shutil.copyfile(source,target)
 pins=json.loads((ROOT/'configs/sources.lock.json').read_text())['sources']
 if a.fetch:
  for name,pin in pins.items():
   path=r/'sources'/name
   if not path.exists():
    subprocess.run(['git','clone','--no-checkout',pin['url'],str(path)],check=True,env=dict(os.environ,GIT_LFS_SKIP_SMUDGE='1'))
    subprocess.run(['git','-C',str(path),'checkout','--detach',pin['commit']],check=True,env=dict(os.environ,GIT_LFS_SKIP_SMUDGE='1'))
   head=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
   origin=subprocess.check_output(['git','-C',str(path),'remote','get-url','origin'],text=True).strip()
   if head!=pin['commit'] or origin!=pin['url']:raise ValueError('Existing source differs: '+name)
   patch=ROOT/'patches'/(name+'-rocm.patch')
   if patch.exists():
    reverse=subprocess.run(['git','-C',str(path),'apply','--reverse','--check',str(patch)],capture_output=True)
    if reverse.returncode:
     if subprocess.check_output(['git','-C',str(path),'status','--porcelain'],text=True).strip():raise ValueError('Dirty source: '+name)
     subprocess.run(['git','-C',str(path),'apply','--check',str(patch)],check=True)
     subprocess.run(['git','-C',str(path),'apply',str(patch)],check=True)
 print('STAGED_REFERENCE_HARNESS; no model, weight or dataset execution')
if __name__=='__main__':main()
