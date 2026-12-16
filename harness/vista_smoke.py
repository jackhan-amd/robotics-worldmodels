"""Run the publisher's IMG sampling example on ROCm and record actual outputs."""
from pathlib import Path
import os,sys,json,time,runpy,hashlib
R=Path(sys.argv[1]);source=R/'sources/vista';os.chdir(source);sys.path.insert(0,str(source))
import torch,cv2
from PIL import Image
assert torch.version.hip and torch.cuda.is_available()
props=torch.cuda.get_device_properties(0)
assert 'gfx942' in props.gcnArchName
torch.cuda.reset_peak_memory_stats()
# Use a frame from the publisher-supplied Cosmos driving input, through Vista's IMG API.
cap=cv2.VideoCapture(str(R/'inputs/urban_freeway_front_wide.mp4'));ok,frame=cap.read();cap.release();assert ok
folder=source/'image_folder';folder.mkdir(exist_ok=True)
Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).save(folder/'urban_freeway.png')
import sample_utils
from vwm.modules.diffusionmodules.model import MemoryEfficientAttnBlock,AttnBlock
# Reuse the publisher's mathematically equivalent native SDPA implementation:
# the ROCm xformers backend cannot handle this VAE's FP32, head-dim=512 input.
MemoryEfficientAttnBlock.attention=AttnBlock.attention
checks=[];original_load=torch.nn.Module.load_state_dict
def checked_load(self,state_dict,*args,**kwargs):
 result=original_load(self,state_dict,*args,**kwargs)
 if self.__class__.__name__=='DiffusionEngine':
  checks.append(dict(missing=list(result.missing_keys),unexpected=list(result.unexpected_keys)))
  print('CHECKPOINT_KEYS:'+json.dumps(checks[-1]),flush=True)
  assert not result.missing_keys,'Checkpoint missing weights'
  assert all(k.endswith(('.k_adapter_action_control.weight','.v_adapter_action_control.weight')) for k in result.unexpected_keys),'Unexpected non-adapter checkpoint keys'
 return result
torch.nn.Module.load_state_dict=checked_load
original_save=sample_utils.perform_save_locally
outputs=[]
def checked_save(path,samples,*args,**kwargs):
 assert torch.isfinite(samples).all(),'Non-finite generated samples'
 outputs.append(dict(shape=list(samples.shape),device=str(samples.device),minimum=float(samples.min()),maximum=float(samples.max())))
 return original_save(path,samples,*args,**kwargs)
sample_utils.perform_save_locally=checked_save
(source/'ckpts').mkdir(exist_ok=True)
dest=source/'ckpts/vista.safetensors'
if not dest.exists():dest.symlink_to(R/'models/vista/vista.safetensors')
sys.argv=['sample.py','--dataset','IMG','--n_steps','10','--n_rounds','1','--n_frames','25','--seed','23','--rand_gen','--save',str(R/'outputs/vista')]
start=time.monotonic()
runpy.run_path(str(source/'sample.py'),run_name='__main__')
torch.cuda.synchronize()
result=dict(status='PASS',scope='Official IMG example; one generated clip; no driving/control accuracy claim',model='Vista',torch=torch.__version__,hip=torch.version.hip,gpu_arch=props.gcnArchName,gpu_memory=props.total_memory,wall_s=time.monotonic()-start,peak_memory=torch.cuda.max_memory_allocated(),frames=25,sampling_steps=10,seed=23,height=576,width=1024,weight_loading=checks,outputs=outputs,input='Cosmos supplied urban_freeway front_wide first frame',checkpoint_sha256=hashlib.sha256((R/'models/vista/vista.safetensors').read_bytes()).hexdigest())
(R/'outputs/vista-result.json').write_text(json.dumps(result,indent=2))
print('SMOKE_RESULT_JSON:'+json.dumps(result),flush=True)
