"""Reuse the reviewed smoke preparation; benchmark native model calls in memory."""
from pathlib import Path
import sys,os,runpy,importlib,copy
R=Path(sys.argv[1]);case=sys.argv[2]
sys.path.insert(0,str(R))
from bench_common import benchmark
def smoke_source(name):
 path=R/(name+'_smoke.py');text=path.read_text()
 text=text.replace("R/'outputs/", "Path(os.environ['WORLD_BENCH_OUTPUT'])/'")
 if name=='vista':
  n=int(case.split('-')[1]) if '-' in case else 10
  text=text.replace("'--n_steps','10'",f"'--n_steps','{n}'").replace('sampling_steps=10',f'sampling_steps={n}')
 target=Path(os.environ['WORLD_BENCH_OUTPUT']);target.mkdir(parents=True,exist_ok=True)
 (target/(name+'_preparation.py')).write_text(text)
 exec(compile(text,str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
if case=='mile':
 sys.path.insert(0,str(R/'sources/mile'))
 # Install the interception before the smoke imports the native model class.
 import timm
 original=runpy.run_path
 # The smoke defers CARLA imports before loading Mile. Patch that class at import.
 import builtins
 old_import=builtins.__import__;installed=False;pre_installed=False;pre_state={}
 def intercept(name,*a,**kw):
  global installed,pre_installed
  result=old_import(name,*a,**kw)
  if name=='mile.models.preprocess' and not pre_installed and hasattr(sys.modules[name],'PreProcess'):
   pre_installed=True;pre_cls=sys.modules[name].PreProcess;pre_fn=pre_cls.forward
   def captured_pre(self,batch,*args,**kwargs):
    pre_state.update(raw=copy.deepcopy(batch),owner=self,function=pre_fn)
    return pre_fn(self,batch,*args,**kwargs)
   pre_cls.forward=captured_pre
  if name=='mile.models.mile' and not installed:
   installed=True;cls=sys.modules[name].Mile;fn=cls.observe_and_imagine
   def measured(self,*args,**kwargs):
    metadata={'batch':1,'context_frames':6,'future_steps':6,'initial_seed':23,'parameter_dtypes':sorted({str(p.dtype)for p in self.parameters()})}
    value=benchmark('mile-model',lambda:fn(self,*args,**kwargs),warmup=3,minimum=50,maximum=2000,min_seconds=10,units={'future_states_per_s':6},parameters=metadata,scope='GPU-resident preprocessed observations to six imagined BEV/action states; preprocessing, checkpoint loading and rendering excluded')
    del value
    def prepare():pre_state['request']=copy.deepcopy(pre_state['raw'])
    def pipeline():
     batch=pre_state['function'](pre_state['owner'],pre_state['request'])
     return fn(self,batch,**kwargs)
    return benchmark('mile-pipeline',pipeline,prepare=prepare,warmup=3,minimum=50,maximum=2000,min_seconds=10,units={'future_states_per_s':6},parameters=metadata,scope='Raw GPU-resident diagnostic observation through native PreProcess and observe_and_imagine; checkpoint loading, camera IO, request reset and rendering excluded')
   cls.observe_and_imagine=measured
  return result
 builtins.__import__=intercept
 smoke_source('mile')
elif case.startswith('vista'):
 sys.path[:0]=[str(R/'sources/vista'),str(R/'overlays/vista')]
 import sample_utils
 fn=sample_utils.do_sample
 def measured(images,model,sampler,value_dict,*args,**kwargs):
  state={};steps=int(case.split('-')[1]) if '-' in case else 10
  def prepare():state['values']=copy.deepcopy(value_dict)
  return benchmark(f'vista-{steps}',lambda:fn(images,model,sampler,state['values'],*args,**kwargs),warmup=1,minimum=3,maximum=3,min_seconds=0,
   prepare=prepare,units={'decoded_frames_per_s':25,'unconditioned_frame_slots_per_s':24},playback_seconds=25/10,
   parameters={'batch':1,'frames':25,'conditioning_frames':1,'width':1024,'height':576,'denoising_steps':steps,'initial_seed':23,'lowvram_mode':bool(sample_utils.lowvram_mode),'playback_fps':10},
   scope='Native do_sample: conditioning, VAE encoding, denoising, VAE decoding and configured device transfers; model deserialization, input image file decoding, input reset and output serialization excluded')
 sample_utils.do_sample=measured
 # Keep the final result in memory; the benchmark does not serialize each repeat.
 sample_utils.perform_save_locally=lambda *a,**k:None
 smoke_source('vista')
else:raise ValueError(case)
