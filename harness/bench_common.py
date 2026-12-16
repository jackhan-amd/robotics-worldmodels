"""Synchronized single-request benchmarks and read-only device telemetry."""
from pathlib import Path
import json,time,threading,statistics,os
import torch

def tensors(x):
 if isinstance(x,torch.Tensor):yield x
 elif isinstance(x,dict):
  for v in x.values():yield from tensors(v)
 elif isinstance(x,(list,tuple)):
  for v in x:yield from tensors(v)

def validate(x):
 values=list(tensors(x))
 if values:
  assert all(torch.isfinite(v).all().item() for v in values if v.is_floating_point()),'Non-finite model output'
 else:
  import numpy as np
  def arrays(v):
   if isinstance(v,np.ndarray):yield v
   elif isinstance(v,dict):
    for z in v.values():yield from arrays(z)
   elif isinstance(v,(tuple,list)):
    try:
     a=np.asarray(v)
     if a.dtype.kind in 'biufc':yield a;return
    except (TypeError,ValueError):pass
    for z in v:yield from arrays(z)
  a=list(arrays(x));assert a and all(np.isfinite(v).all() for v in a)

class Telemetry:
 def __init__(self):
  paths=list(Path('/sys/class/drm').glob('card[0-9]*/device'))
  paths=sorted([p for p in paths if (p/'gpu_busy_percent').exists()],key=lambda p:str(p.resolve()))
  self.device=paths[0] if paths else None
  self.samples=[];self.stop=threading.Event()
 def read(self):
  row={'t':time.perf_counter()}
  if self.device:
   for key,rel,scale in [('busy_pct','gpu_busy_percent',1),('vram_bytes','mem_info_vram_used',1)]:
    try:row[key]=float((self.device/rel).read_text())*scale
    except (OSError,ValueError):pass
   power=list(self.device.glob('hwmon/hwmon*/power1_average')) or list(self.device.glob('hwmon/hwmon*/power1_input'))
   if power:
    try:row['power_w']=int(power[0].read_text())/1e6
    except (OSError,ValueError):pass
  self.samples.append(row)
 def start(self):
  self.read()
  def loop():
   while not self.stop.wait(.2):self.read()
  self.thread=threading.Thread(target=loop,daemon=True);self.thread.start()
 def finish(self):
  self.stop.set();self.thread.join();self.read()
  result={'sampling_interval_s':.2,'samples':self.samples,'device_pci':self.device.resolve().name if self.device else None,'power_unit':'W from hwmon microW; instantaneous input used when average is unavailable'}
  for key in ['busy_pct','vram_bytes','power_w']:
   a=[x[key] for x in self.samples if key in x]
   if a:result[key]={'mean':statistics.mean(a),'max':max(a),'min':min(a)}
  a=[x for x in self.samples if 'power_w' in x]
  if len(a)>1:result['estimated_energy_j']=sum((b['t']-a0['t'])*(a0['power_w']+b['power_w'])/2 for a0,b in zip(a,a[1:]))
  return result

def benchmark(name,fn,*,warmup=3,minimum=50,maximum=500,min_seconds=10,units=None,parameters=None,scope='',playback_seconds=None,prepare=None):
 assert torch.version.hip and torch.cuda.is_available()
 assert torch.cuda.device_count()==1,'This protocol measures exactly one visible GPU'
 props=torch.cuda.get_device_properties(0);assert 'gfx942' in props.gcnArchName
 if prepare:prepare()
 torch.cuda.synchronize();cold_start=time.perf_counter();last=fn();torch.cuda.synchronize();first_s=time.perf_counter()-cold_start
 validate(last);del last
 for _ in range(max(0,warmup-1)):
  if prepare:prepare()
  last=fn();torch.cuda.synchronize();del last
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
 from torch._dynamo.utils import counters
 before_compile={k:int(counters['stats'].get(k,0)) for k in ['unique_graphs','calls_captured']}
 telemetry=Telemetry();telemetry.start();samples=[];elapsed=0
 while len(samples)<maximum and (len(samples)<minimum or elapsed<min_seconds):
  if prepare:prepare()
  torch.cuda.synchronize();t0=time.perf_counter();last=fn();torch.cuda.synchronize();dt=time.perf_counter()-t0
  samples.append(dt);elapsed+=dt
  if len(samples)%10==0 or minimum<10:print(f'BENCH_PROGRESS {name}: sample={len(samples)} seconds={dt:.6f}',flush=True)
  if len(samples)<maximum and (len(samples)<minimum or elapsed<min_seconds):del last
 peak_allocated=torch.cuda.max_memory_allocated();peak_reserved=torch.cuda.max_memory_reserved()
 sensors=telemetry.finish();validate(last)
 after_compile={k:int(counters['stats'].get(k,0)) for k in ['unique_graphs','calls_captured']}
 assert before_compile==after_compile,'Compilation occurred during measured requests; increase warmup'
 ordered=sorted(samples)
 def quantile(q):
  p=(len(ordered)-1)*q;i=int(p);return ordered[i]+(ordered[min(i+1,len(ordered)-1)]-ordered[i])*(p-i)
 result=dict(status='PASS',name=name,scope=scope,parameters=parameters or {},warmup_calls=warmup,first_call_s=first_s,
  samples_s=samples,measured_calls=len(samples),total_measured_s=elapsed,latency_s=dict(mean=statistics.mean(samples),median=statistics.median(samples),min=min(samples),max=max(samples),p95=quantile(.95) if len(samples)>=20 else None),
  requests_per_s=len(samples)/elapsed,throughput={k:v*len(samples)/elapsed for k,v in (units or {}).items()},units_per_request=units or {},
  torch_peak_allocated_bytes=peak_allocated,torch_peak_reserved_bytes=peak_reserved,compile_counters_before=before_compile,compile_counters_after=after_compile,
  torch=torch.__version__,hip=torch.version.hip,device=props.name,gpu_arch=props.gcnArchName,gpus=1,telemetry=sensors)
 result['runtime_environment']={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MIOPEN_FIND_MODE','TORCH_COMPILE_DISABLE','GEAK_ACTION_COMPILE','GEAK_COSMOS_COMPILE','GEAK_VAE_T1','GEAK_ACTION_BF16']}
 if playback_seconds is not None:result['playback_realtime_factor']=playback_seconds*len(samples)/elapsed
 if 'estimated_energy_j' in sensors:result['estimated_device_joules_per_request']=sensors['estimated_energy_j']/len(samples)
 root=Path(os.environ['WORLD_BENCH_OUTPUT']);root.mkdir(parents=True,exist_ok=True)
 (root/(name+'.json')).write_text(json.dumps(result,indent=2))
 print('BENCH_RESULT '+json.dumps({k:v for k,v in result.items() if k not in ['telemetry','samples_s']}),flush=True)
 return last
