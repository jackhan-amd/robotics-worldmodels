"""Benchmark the publisher's resident multiview pipeline, then save its last output."""
from pathlib import Path
import os,sys,runpy,copy,faulthandler
R=Path(sys.argv.pop(1));script=Path(sys.argv.pop(1))
sys.path.insert(0,str(R))
from bench_common import benchmark
from cosmos_predict2._src.predict2_multiview.scripts.inference import Vid2VidInference
original=Vid2VidInference.generate_from_batch
def measured(self,data_batch,*args,**kwargs):
 state={};steps=int(kwargs.get('num_steps',35))
 def prepare():state['batch']=copy.deepcopy(data_batch)
 return benchmark(f'cosmos-{steps}',lambda:original(self,state['batch'],*args,**kwargs),warmup=1,minimum=3,maximum=3,min_seconds=0,prepare=prepare,
  units={'decoded_view_frames_per_s':203},playback_seconds=29/30,
  parameters={'batch':1,'views':7,'frames_per_view':29,'decoded_frames':203,'width':1280,'height':720,'denoising_steps':steps,'seed':0,'guidance':3,'fps':30,'context_parallel_size':1,'input_reset':'deep copy outside timed requests'},
  scope='Native generate_from_batch from an in-memory prepared video/text batch through conditioning, VAE encoding, denoising and decoded video tensor; checkpoint loading, file decoding, batch reset and video serialization excluded')
Vid2VidInference.generate_from_batch=measured
faulthandler.enable();faulthandler.dump_traceback_later(300,repeat=True)
runpy.run_path(str(script),run_name='__main__')
faulthandler.cancel_dump_traceback_later()
