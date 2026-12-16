"""Validate publication inputs and reviewed arithmetic without model execution."""
import ast,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 errors=[];files=[p for p in ROOT.rglob('*') if p.is_file() and not any(x in {'.git','.runtime','__pycache__'} for x in p.relative_to(ROOT).parts)]
 for p in files:
  rel=p.relative_to(ROOT)
  if p.suffix in {'.pt','.pth','.safetensors','.mp4','.zip','.gz'}:errors.append(str(rel)+': runtime payload')
  if p.suffix not in {'.py','.sh','.md','.json','.txt'}:continue
  text=p.read_text(encoding='utf-8')
  if re.search(r'(?:[A-Za-z]:[\\/]Users[\\/]|/mnt/hammerspace/[A-Za-z0-9]|/home/(?:jackhan|aac)/)',text):errors.append(str(rel)+': private path')
  if re.search(r'hf_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}',text):errors.append(str(rel)+': credential pattern')
  if p.suffix=='.py':ast.parse(text,filename=str(rel))
  if p.suffix=='.json':json.loads(text)
  if p.suffix=='.md':
   for link in re.findall(r'\]\(([^)]+)\)',text):
    target=link.split('#',1)[0]
    if not target or re.match(r'[a-zA-Z][\w+.-]*:',target):continue
    path=(p.parent/target).resolve()
    if not path.is_relative_to(ROOT) or not path.exists():errors.append(str(rel)+': broken link '+link)
 pins=json.loads((ROOT/'configs/sources.lock.json').read_text())['sources']
 for name,pin in pins.items():
  if not re.fullmatch('[0-9a-f]{40}',pin['commit']):errors.append(name+': mutable source')
  if not (ROOT/'licenses'/(name+'-LICENSE')).exists():errors.append(name+': missing notice')
 cases=json.loads((ROOT/'configs/reviewed-results.json').read_text())['cases']
 for name,row in cases.items():
  if row['device']!='AMD Instinct MI300X' or row['gpus']!=1:errors.append(name+': unexpected device claim')
  if abs(row['requests_per_s']*row['latency_s']['mean']-1)>1e-10:errors.append(name+': inconsistent latency/rate')
  for unit,n in row['units_per_request'].items():
   if abs(row['throughput'][unit]-n*row['requests_per_s'])>1e-9:errors.append(name+': inconsistent throughput')
 captures=json.loads((ROOT/'assets/screenshots/manifest.json').read_text())
 for name,record in captures.items():
  if hashlib.sha256((ROOT/'assets/screenshots'/name).read_bytes()).hexdigest()!=record['sha256']:errors.append(name+': capture changed')
 if errors:raise SystemExit('\n'.join(errors))
 print(f'CHECK_PASS: {len(files)} publication files, {len(cases)} reviewed profiles; syntax, links, pins, privacy and arithmetic checked. No GPU execution.')
if __name__=='__main__':main()
