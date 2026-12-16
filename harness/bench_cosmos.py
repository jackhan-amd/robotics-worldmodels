from pathlib import Path
import os,sys,json,subprocess
R=Path(sys.argv[1]);steps=int(sys.argv[2]);source=R/'sources/cosmos'
out=Path(os.environ['WORLD_BENCH_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
data=json.loads((R/'inputs/cosmos-multiview/urban_freeway.json').read_text());data['num_steps']=steps
# Resolve only the supplied publisher input paths; preserve every scene parameter.
for key,value in data.items():
 if isinstance(value,dict) and 'video_path' in value:value['video_path']=str(R/'inputs/cosmos-multiview'/value['video_path'])
data['prompt_path']=str(R/'inputs/cosmos-multiview'/data['prompt_path'])
request=out/'request.json';request.write_text(json.dumps(data,indent=2))
env=dict(os.environ)
env['PATH']=str(R/'overlays/uv/bin')+os.pathsep+env['PATH']
env['UV_CACHE_DIR']=str(R/'cache/uv');env['UV_PYTHON_INSTALL_DIR']=str(R/'cache/uv-python')
env['PYTHONPATH']=os.pathsep.join(map(str,[R,R/'overlays/cv-headless',R/'envs/cosmos312/lib/python3.12/site-packages',R/'overlays/cosmos',R/'overlays/fam',R/'overlays/vista',source,source/'packages/cosmos-oss']))
env.update(COSMOS_TRAINING='1',COSMOS_SMOKE='0',COSMOS_REPLICATE_TEXT_ENCODER='0',NVTE_USE_ROCM='1',NVTE_FUSED_ATTN='0',NVTE_FUSED_ATTN_CK='0',NVTE_FUSED_ATTN_AOTRITON='0',NVTE_FLASH_ATTN='0')
command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=1',str(R/'bench_cosmos_worker.py'),str(R),str(source/'examples/multiview.py'),'-i',str(request),'-o',str(out/'native-output'),'--inference-type','video2world','--context-parallel-size','1','--disable-guardrails']
subprocess.run(command,env=env,cwd=source,check=True)
