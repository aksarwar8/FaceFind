"""Original procedural, non-biometric trajectory and MJPG fixtures."""
from dataclasses import dataclass
from math import sin
from pathlib import Path

import cv2
import numpy as np

from video_tracking.tracker import Detection


WIDTH, HEIGHT, FRAMES, FPS = 360, 216, 90, 25
SCENARIOS = ("linear","acceleration","crossing","occlusion_short","occlusion_long",
             "clutter","entry_exit","camera")
SEEDS = {"development":(101,102),"holdout":(301,302,303)}


@dataclass
class Scene:
    label: str
    truth: list
    observations: list
    times: list
    occlusions: tuple
    paints: list


def clipped(x,y,w,h):
    return max(x,0),max(y,0),min(x+w,WIDTH),min(y+h,HEIGHT)


def trajectory(index, scenario, phase):
    i = index
    x1,x2 = 30+(2.8+phase)*i, 295-(2.3-phase)*i
    y1,y2 = 65+4*sin(i/18), 148+5*sin(i/19)
    if scenario=="acceleration":
        x1,x2 = 30+.56*i+.028*i*i, 293-3.9*i+.018*i*i
    elif scenario=="crossing":
        x1,x2 = 23+(3.18+phase)*i, 310-(3.15-phase)*i
        y1,y2 = 91, 101
    elif scenario=="entry_exit":
        x1,x2 = -48+4*i, 230+3.0*i
    elif scenario=="camera":
        shift = 25*sin(i/7+phase)+7*sin(i/2.5)
        x1,x2 = x1+shift,x2+shift
        y1,y2 = y1+13*sin(i/7),y2+13*sin(i/7)
    return ((x1,y1),(x2,y2))


def make_scene(seed, scenario):
    rng = np.random.default_rng(seed*97+SCENARIOS.index(scenario))
    phase = rng.uniform(-.25,.25)
    gaps = ((1,37+seed%3,45+seed%3),) if scenario=="occlusion_short" else \
           (((1,33+seed%3,55+seed%3),) if scenario=="occlusion_long" else ())
    truth, observations, times, paints = [],[],[],[]
    clock=0.0
    for i in range(FRAMES):
        gt, detected, canvas = {},[],[]
        for k,(x,y) in enumerate(trajectory(i,scenario,phase),1):
            w,h = 28 + (seed+k)%5, 19+(seed+2*k)%4
            box=clipped(x,y,w,h)
            visible=max(0,box[2]-box[0])*max(0,box[3]-box[1])
            if visible<.40*w*h:
                continue
            gt[k]=box
            occult=any(label==k and start<=i<end for label,start,end in gaps)
            low=(i+k*3+seed)%19 in (3,4,5) or any(
                label==k and (start-2<=i<start or end<=i<end+2) for label,start,end in gaps)
            omitted=occult or (i+seed+k*5)%29==0
            if not omitted:
                noise = 2.8 if scenario=="clutter" else 1.2
                dx,dy,dw,dh=rng.normal(0,noise,4)
                candidate=clipped(x+dx,y+dy,w+dw,h+dh)
                if candidate[2]>candidate[0] and candidate[3]>candidate[1]:
                    detected.append(Detection(candidate,.39 if low else .92))
            if not occult and (i+seed+k*3)%43!=0:
                core=clipped(x+(3 if low else 0),y,w-(7 if low else 0),h)
                canvas.append((core,113 if low else 223))
        if scenario=="clutter" and (i+seed)%29 in (5,6,7):
            false=(142+seed%15,154,161+seed%15,169)
            detected.append(Detection(false,.80 if i%2 else .43))
            canvas.append((false,215 if i%2 else 100))
        if (i+seed)%31==0:
            false=(132,38,146,49)
            detected.append(Detection(false,.31))
            canvas.append((false,89))
        rng.shuffle(detected)
        truth.append(gt)
        observations.append(detected)
        paints.append(canvas)
        times.append(clock)
        clock+= ((.028,.057,.035)[i%3] if scenario=="camera" else 1/FPS)
    return Scene(f"{seed}-{scenario}",truth,observations,times,gaps,paints)


def scenes(split):
    return [make_scene(seed,scenario) for seed in SEEDS[split] for scenario in SCENARIOS]


def create_clip(path: Path, scene):
    with path.open("xb"):
        pass
    sink=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),FPS,(WIDTH,HEIGHT))
    try:
        if not sink.isOpened():
            raise ValueError("MJPG writer unavailable")
        for objects in scene.paints:
            image=np.full((HEIGHT,WIDTH,3),22,np.uint8)
            for box,green in objects:
                x1,y1,x2,y2=map(round,box)
                image[y1:y2,x1:x2]=(20,green,24)
            sink.write(image)
    finally:
        sink.release()
