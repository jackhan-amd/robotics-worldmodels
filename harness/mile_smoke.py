"""Checkpoint-backed MILE inference on a publisher demo image; not CARLA evaluation."""
from pathlib import Path
import sys,os,json,time,hashlib,math
R=Path(sys.argv[1]);src=R/'sources/mile';sys.path.insert(0,str(src));os.chdir(src)
import torch,numpy as np,timm
from PIL import Image
assert torch.version.hip and torch.cuda.is_available()
torch.manual_seed(23)
props=torch.cuda.get_device_properties(0);assert 'gfx942' in props.gcnArchName
ckpt=torch.load(R/'models/mile/mile.ckpt',map_location='cpu',weights_only=False)
hp=ckpt['hyper_parameters'];print('HYPERPARAMETER_KEYS',list(hp),flush=True)
if 'hparams' in hp:hp=hp['hparams']
(R/'outputs/mile-config.json').write_text(json.dumps(hp,indent=2,default=str))
from mile.config import get_cfg
cfg=get_cfg(cfg_dict=hp)
# Defer a CARLA-only GPS helper import. The frustum-pooling math is unchanged.
path=src/'mile/utils/geometry_utils.py';original=path.read_text()
old='from mile.data.dataset_utils import preprocess_gps'
new='def preprocess_gps(*args, **kwargs):\n    from mile.data.dataset_utils import preprocess_gps as impl\n    return impl(*args, **kwargs)'
if '\n'+old+'\n' in original:original=original.replace('\n'+old+'\n','\n'+new+'\n')
original=original.replace('dtype=np.bool)', 'dtype=np.bool_)')
path.write_text(original)
create=timm.create_model
def no_download(*args,**kwargs):
 kwargs['pretrained']=False
 return create(*args,**kwargs)
timm.create_model=no_download
from mile.models.mile import Mile
from mile.models.preprocess import PreProcess
from mile.constants import BIRDVIEW_COLOURS
model=Mile(cfg)
state={k[len('model.'):]:v for k,v in ckpt['state_dict'].items()if k.startswith('model.')}
loaded=model.load_state_dict(state,strict=True);model=model.eval().cuda()
pre=PreProcess(cfg).eval().cuda()
gif=Image.open(R/'inputs/mile_driving_in_imagination.gif').convert('RGB')
rgb=gif.crop((0,0,gif.width//3,gif.height)).resize((cfg.IMAGE.SIZE[1],cfg.IMAGE.SIZE[0]))
image=torch.from_numpy(np.asarray(rgb).copy()).permute(2,0,1).unsqueeze(0).unsqueeze(0).cuda()
image=image.repeat(1,cfg.RECEPTIVE_FIELD,1,1,1);s=image.shape[1]
h,w=cfg.IMAGE.SIZE;f=w/(2*math.tan(math.radians(cfg.IMAGE.FOV)/2))
K=torch.tensor([[f,0,w/2],[0,f,h/2],[0,0,1]],device='cuda',dtype=torch.float32)[None,None].repeat(1,s,1,1)
extrinsics=torch.eye(4,device='cuda')[None,None].repeat(1,s,1,1)
extrinsics[...,:3,3]=torch.tensor(cfg.IMAGE.CAMERA_POSITION,device='cuda')
batch=dict(image=image,speed=torch.zeros(1,s,1,device='cuda'),intrinsics=K,extrinsics=extrinsics,
 route_map=torch.zeros(1,s,3,cfg.ROUTE.SIZE,cfg.ROUTE.SIZE,device='cuda'),
 throttle_brake=torch.zeros(1,s,1,device='cuda'),steering=torch.zeros(1,s,1,device='cuda'),
 route_command=torch.full((1,s),3,device='cuda',dtype=torch.long),route_command_next=torch.full((1,s),3,device='cuda',dtype=torch.long),
 gps_vector=torch.zeros(1,s,2,device='cuda'),gps_vector_next=torch.zeros(1,s,2,device='cuda'))
torch.cuda.reset_peak_memory_stats();start=time.monotonic()
with torch.inference_mode():
 batch=pre(batch)
 observed,future=model.observe_and_imagine(batch,predict_action=True,future_horizon=6)
torch.cuda.synchronize()
assert torch.isfinite(future['action']).all() and torch.isfinite(future['bev_segmentation_1']).all()
out=R/'outputs/mile';out.mkdir(exist_ok=True)
for step in [0,5]:
 labels=future['bev_segmentation_1'][0,step].argmax(0).cpu().numpy()
 Image.fromarray(BIRDVIEW_COLOURS[labels]).save(out/f'imagined-bev-{step:02d}.png')
rgb.save(out/'input-demo-rgb.png')
result=dict(status='MODEL_ONLY_PASS',model='MILE',scope='Checkpoint-backed native observe_and_imagine; repeated publisher demo RGB with diagnostic zero route/speed/GPS/action inputs and nominal camera geometry; NOT CARLA closed-loop or driving accuracy',torch=torch.__version__,hip=torch.version.hip,gpu_arch=props.gcnArchName,context_frames=s,future_steps=6,seed=23,strict_model_weight_load=True,action_shape=list(future['action'].shape),bev_shape=list(future['bev_segmentation_1'].shape),wall_s=time.monotonic()-start,peak_memory=torch.cuda.max_memory_allocated(),action=future['action'].cpu().tolist())
(R/'outputs/mile-result.json').write_text(json.dumps(result,indent=2));print('SMOKE_RESULT_JSON:'+json.dumps(result),flush=True)
