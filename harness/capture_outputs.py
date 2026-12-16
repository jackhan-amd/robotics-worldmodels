"""Extract unedited output frames from the accepted native video."""
from pathlib import Path
import sys,json,hashlib,argparse
parser=argparse.ArgumentParser()
parser.add_argument('workspace',type=Path)
parser.add_argument('--video',type=Path)
parser.add_argument('--dest',type=Path)
args=parser.parse_args()
r=args.workspace;sys.path.insert(0,str(r/'overlays/cv-headless'))
import cv2,numpy as np
if args.video is None:
 receipt=json.loads((r/'outputs/cosmos-result.json').read_text());assert receipt['status']=='PASS'
 video=r/'outputs'/receipt['videos'][0]['file']
else:video=args.video
cap=cv2.VideoCapture(str(video));assert cap.isOpened()
frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
assert frames>=25
dest=args.dest or r/'outputs/cosmos-captures';dest.mkdir(parents=True,exist_ok=True)
checks=[]
for index in [12,24]:
 cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read();assert ok
 assert np.isfinite(frame).all() and frame.std()>1,'Empty or non-finite decoded output'
 target=dest/f'predicted-frame-{index:02d}.png'
 assert cv2.imwrite(str(target),frame)
 checks.append(dict(frame_index=index,height=frame.shape[0],width=frame.shape[1],sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
cap.release()
metadata=dict(frames=frames,fps=fps,video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),captures=checks,scope='Unedited decoded output frames; not a pixel-quality evaluation')
(dest/'capture-metadata.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2))
