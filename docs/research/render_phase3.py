"""Render aggregate plots for the Phase 3 procedural tracking experiments."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.evaluation.phase3_fixtures import make_scene


ARMS = ("framewise","greedy","hungarian","sort","two_stage")
LABELS = ("Frame-wise","Greedy IoU","Hungarian IoU","SORT-style","Two-stage")
COLORS = ("#185783","#197e6e","#cb7135","#66519b","#9b4372")
INTERVALS = (1,2,3,5,10)


def load(root,name):
    return json.loads((root/name).read_text(encoding="utf-8"))


def save(fig,root,name):
    fig.tight_layout()
    fig.savefig(root/(name+".svg"),metadata={"Date":None})
    plt.close(fig)


def style(ax,title,x,y):
    ax.set(title=title,xlabel=x,ylabel=y)
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.22)


def tracker_bar(hold,dst,key,title,y,name):
    fig,ax=plt.subplots(figsize=(8.5,4.5))
    position=np.arange(5)
    for offset,modality,color in ((-.18,"fixture",COLORS[0]),(.18,"video",COLORS[2])):
        values=[hold["strategy"][arm][modality]["all"][key] for arm in ARMS]
        ax.bar(position+offset,values,.32,color=color,label=modality.capitalize())
    ax.set_xticks(position,LABELS)
    if key=="idf1":
        ax.set_ylim(0,1)
    else:
        ax.set_yscale("symlog",linthresh=10)
    style(ax,title,"Tracker",y)
    ax.legend(frameon=False)
    save(fig,dst,name)


def run(src,dst):
    hold=load(src,"holdout.json")
    timing=load(src,"timing-final.json")["metrics"]
    motion=load(src,"motion-schedule.json")["schedule"]
    schedule=hold["schedule"]
    tracker_bar(hold,dst,"idf1","Held-out anonymous object identity agreement","IDF1","idf1-by-tracker")
    tracker_bar(hold,dst,"switches","Held-out anonymous ID switches","Switches (symlog scale)","id-switches")

    def key(prefix,i):
        return ("sort" if prefix else hold["selection"]["selected"]) if i==1 else f"{prefix}interval-{i}"

    fig,ax=plt.subplots(figsize=(7.6,4.4))
    for prefix,source,label,color in (("",schedule,"Greedy IoU",COLORS[0]),("sort-",motion,"SORT-style",COLORS[2])):
        fps=[timing[key(prefix,i)]["processing_fps"] for i in INTERVALS]
        quality=[source[str(i)]["video"]["all"]["idf1"] for i in INTERVALS]
        ax.scatter(fps,quality,color=color,label=label)
        for x,y,i in zip(fps,quality,INTERVALS):
            ax.annotate(str(i),(x,y),xytext=(5,2),textcoords="offset points",color=color)
    style(ax,"Encoded-video tracking quality and measured throughput","Processing FPS (source is 25 FPS)","IDF1")
    ax.set_ylim(0,1)
    ax.legend(frameon=False)
    save(fig,dst,"quality-throughput")

    fig,ax=plt.subplots(figsize=(7.2,4.1))
    ax.bar([str(i) for i in INTERVALS],[schedule[str(i)]["video"]["all"]["calls"] for i in INTERVALS],color=COLORS[1])
    style(ax,"Detector calls on 24 held-out clips","Detector interval (frames)","Calls across 2,160 frames")
    save(fig,dst,"interval-calls")

    fig,ax=plt.subplots(figsize=(7.9,4.5))
    for source,label,color in ((schedule,"Greedy IoU",COLORS[0]),(motion,"SORT-style",COLORS[2])):
        for measure,marker in (("idf1","o-"),("mota","s--")):
            ax.plot(INTERVALS,[source[str(i)]["video"]["all"][measure] for i in INTERVALS],marker,
                    color=color,label=f"{label} · {measure.upper()}")
    ax.set_xticks(INTERVALS)
    ax.set_ylim(0,1)
    style(ax,"Encoded-video quality versus fixed frame interval","Detector interval (frames)","Score")
    ax.legend(frameon=False,ncols=2,fontsize=8)
    save(fig,dst,"interval-quality")

    fig,ax=plt.subplots(figsize=(8.5,4.7))
    keys=["greedy","interval-2","interval-5","sort","sort-interval-3","sort-interval-5"]
    bottoms=np.zeros(len(keys))
    for field,color in zip(("decode","preprocess","detector","tracker","analytics","residual"),
                           (*COLORS,"#aeaa9a")):
        y=[timing[k]["exclusive_stage_mean_ms"][field] for k in keys]
        ax.bar(range(len(keys)),y,bottom=bottoms,label=field.capitalize(),color=color)
        bottoms+=y
    ax.set_xticks(range(len(keys)),["Greedy 1","Greedy 2","Greedy 5","SORT 1","SORT 3","SORT 5"])
    style(ax,"Mean per-frame core latency","Tracker and detector interval","Milliseconds/frame")
    ax.legend(frameon=False,ncols=3,fontsize=8)
    save(fig,dst,"latency-breakdown")

    fig,axes=plt.subplots(1,2,figsize=(9.2,4.1))
    for ax,name in zip(axes,("crossing","camera")):
        scene=make_scene(301,name)
        for j,color in ((1,COLORS[0]),(2,COLORS[2])):
            xy=np.array([[(b[0]+b[2])/2,(b[1]+b[3])/2] for sample in scene.truth if (b:=sample.get(j))])
            ax.plot(xy[:,0],xy[:,1],"-",color=color,label=f"Object {j}")
            ax.scatter(xy[::12,0],xy[::12,1],color=color,s=16)
        ax.set_xlim(0,360)
        ax.set_ylim(216,0)
        style(ax,name.capitalize(),"Frame x (px)","Frame y (px)")
    axes[0].legend(frameon=False)
    save(fig,dst,"synthetic-trajectories")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",type=Path,default=Path(__file__).resolve().parent/"phase3")
    parser.add_argument("--output-dir",type=Path,required=True)
    options=parser.parse_args()
    options.output_dir.mkdir(parents=True,exist_ok=True)
    run(options.source_dir,options.output_dir)
