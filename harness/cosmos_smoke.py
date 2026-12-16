"""Run the publisher's seven-camera native example with full checkpoints."""
from pathlib import Path
import sys,os,subprocess,time,json
R=Path(sys.argv[1]);source=R/'sources/cosmos'
import torch
assert torch.version.hip and torch.cuda.is_available()
gpus=int(os.environ.get('WORLD_MODEL_GPUS','1'))
assert torch.cuda.device_count()==gpus
assert all('gfx942' in torch.cuda.get_device_properties(i).gcnArchName for i in range(gpus))
env=dict(os.environ)
env['PATH']=str(R/'overlays/uv/bin')+os.pathsep+env['PATH']
env['UV_CACHE_DIR']=str(R/'cache/uv')
env['UV_PYTHON_INSTALL_DIR']=str(R/'cache/uv-python')
env['PYTHONPATH']=os.pathsep.join(map(str,[R/'overlays/cv-headless',R/'envs/cosmos312/lib/python3.12/site-packages',R/'overlays/cosmos',R/'overlays/fam',R/'overlays/vista',source,source/'packages/cosmos-oss']))
env.update(COSMOS_TRAINING='1',COSMOS_SMOKE='0',NVTE_USE_ROCM='1',NVTE_FUSED_ATTN='0',NVTE_FUSED_ATTN_CK='0',NVTE_FUSED_ATTN_AOTRITON='0',NVTE_FLASH_ATTN='0')
inputs=R/'inputs/cosmos-multiview/urban_freeway-smoke.json'
data=json.loads(inputs.read_text());data['num_steps']=1;data.pop('num_output_frames',None);inputs.write_text(json.dumps(data,indent=2))
output=R/'outputs'/('cosmos-'+os.environ.get('RUN_ID',str(time.time_ns())))
output.mkdir(exist_ok=False)
command=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={gpus}',str(R/'cosmos_worker.py'),str(source/'examples/multiview.py'),'-i',str(inputs),'-o',str(output),'--inference-type','video2world','--context-parallel-size',str(gpus),'--disable-guardrails']
print(f'COSMOS_FULL_CHECKPOINTS_ENABLED; world_size={gpus}; sampling_steps=1; native frame count',flush=True)
start=time.monotonic();log=output/'worker.log'
with log.open('w')as f:result=subprocess.run(command,env=env,cwd=source,stdout=f,stderr=subprocess.STDOUT,timeout=1500)
print('\n'.join(log.read_text().splitlines()[-80:]),flush=True)
assert result.returncode==0,'Cosmos native multiview worker failed'
videos=list(output.rglob('*.mp4'));assert videos,'No generated video'
sys.path.insert(0,str(R/'overlays/cv-headless'))
import cv2
video_metadata=[]
for video in videos:
 cap=cv2.VideoCapture(str(video));ok,frame=cap.read()
 assert ok and frame.size,'Output video cannot be decoded'
 video_metadata.append(dict(file=str(video.relative_to(R/'outputs')),frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),height=frame.shape[0],width=frame.shape[1]))
 cap.release()
receipt=dict(status='PASS',model='Cosmos Predict2.5 Auto Multiview',scope='Publisher native seven-camera video2world example; one denoising step; full checkpoints, COSMOS_SMOKE=0; output quality not evaluated',torch=torch.__version__,hip=torch.version.hip,gpus=gpus,context_parallel_size=gpus,text_encoder_replicated=os.environ.get('COSMOS_REPLICATE_TEXT_ENCODER')=='1',miopen_find_mode=os.environ.get('MIOPEN_FIND_MODE'),convolution_benchmark=False,seed=0,guidance=3,num_steps=1,wall_s=time.monotonic()-start,videos=video_metadata)
(R/'outputs/cosmos-result.json').write_text(json.dumps(receipt,indent=2));print('SMOKE_RESULT_JSON:'+json.dumps(receipt),flush=True)
