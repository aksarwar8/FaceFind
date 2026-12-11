"""Controlled offline tracking experiments on procedural generic objects."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import ctypes
from ctypes import wintypes
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
from time import perf_counter_ns

import cv2
import numpy as np

from video_tracking.detector import GreenComponents
from video_tracking.runner import process_video
from video_tracking.tracker import Detection, Tracker, TrackerConfig
from video_tracking.video import VideoReader
from .phase3_fixtures import FPS, FRAMES, HEIGHT, WIDTH, create_clip, scenes
from .phase3_metrics import SequenceMetrics, summary


ROOT = Path(__file__).resolve().parents[2]
MODES = ("framewise","greedy","hungarian","sort","two_stage")
INTERVALS = (1,2,3,5,10)
TIMING_LABELS = ("301-linear","301-crossing","302-occlusion_long","303-camera")


def write(path,value):
    with path.open("x",encoding="utf-8") as output:
        json.dump(value,output,indent=2,allow_nan=False)
        output.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def generate(folder):
    folder.mkdir(parents=True,exist_ok=False)
    detector = GreenComponents()
    manifest = {}
    for split in ("development","holdout"):
        for case in scenes(split):
            clip = folder/(case.label+".avi")
            cache = folder/(case.label+".json")
            create_clip(clip,case)
            with VideoReader(clip) as reader:
                detections = [{"time":frame.timestamp,"time_source":frame.time_source,
                               "detections":[asdict(d) for d in detector.detect(detector.preprocess(frame))]}
                              for frame in reader]
                source_fps = reader.source_fps
                terminal = reader.stop_reason
            if len(detections)!=FRAMES or terminal!="eof":
                raise RuntimeError(f"Unexpected fixture decode for {case.label}")
            write(cache,detections)
            manifest[case.label]={"split":split,"body_sha256":digest(clip),"detections_sha256":digest(cache),
                                  "decoder_fps":source_fps,"frames":len(detections),
                                  "pts_frames":sum(row["time_source"]=="decoder" for row in detections)}
    write(folder/"manifest.json",manifest)


def samples(folder, split):
    manifest=read(folder/"manifest.json")
    outputs={"fixture":[],"video":[]}
    for case in scenes(split):
        source=folder/(case.label+".json")
        if digest(source)!=manifest[case.label]["detections_sha256"] or \
                digest(folder/(case.label+".avi"))!=manifest[case.label]["body_sha256"]:
            raise ValueError("The frozen clip or observation cache changed")
        video=read(source)
        outputs["fixture"].append((case,case.times,case.observations))
        outputs["video"].append((case,[r["time"] for r in video],
                                 [[Detection(tuple(d["box"]),d["score"]) for d in obj["detections"]] for obj in video]))
    return outputs


def score(corpus, config, interval):
    result={}
    for modality,sample in corpus.items():
        aggregate=Counter()
        strata=defaultdict(Counter)
        for case, times, observations in sample:
            tracker, metrics = Tracker(config),SequenceMetrics()
            for i,(time,truth) in enumerate(zip(times,case.truth,strict=True)):
                detections=observations[i] if i%interval==0 else None
                metrics.frame(truth,tracker.step(time,detections),detections)
            tally=metrics.totals(case.occlusions)
            tally.update(calls=(len(times)+interval-1)//interval,frames=len(times),sequences=1)
            aggregate.update(tally)
            strata[case.label.split("-",1)[1]].update(tally)
        result[modality]={"all":summary(aggregate),"scenarios":{name:summary(val) for name,val in strata.items()}}
    return result


def means(scored):
    return (statistics.mean(x["all"]["idf1"] for x in scored.values()),
            statistics.mean(x["all"]["mota"] for x in scored.values()))


def stage_development(folder,destination):
    corpus=samples(folder,"development")
    grid={}
    configurations={}
    best={}
    for mode in MODES:
        matrix=[TrackerConfig(mode=mode)] if mode=="framewise" else [
            TrackerConfig(mode=mode,iou=iou,max_age=age) for iou in (.20,.30) for age in (.40,.60)]
        evaluations=[]
        for config in matrix:
            result=score(corpus,config,1)
            evaluations.append((config,result))
        config,results=max(evaluations,key=lambda pair:means(pair[1]))
        configurations[mode]=asdict(config)
        best[mode]=results
        grid[mode]=[{"config":asdict(item),"means":means(value)} for item,value in evaluations]
    selected=max(("greedy","hungarian"),key=lambda mode:means(best[mode]))
    for mode in ("sort","two_stage"):
        au,am=means(best[mode])
        bu,bm=means(best[selected])
        if au>=bu+.02 and am>=bm-.02:
            selected=mode
    config=TrackerConfig(**configurations[selected])
    scheduling={i:score(corpus,config,i) for i in INTERVALS}
    pick=1
    for i in INTERVALS[1:]:
        baseline=scheduling[1]
        trial=scheduling[i]
        if all(trial[k]["all"]["calls"]<baseline[k]["all"]["calls"] and
               trial[k]["all"]["idf1"]>=baseline[k]["all"]["idf1"]-.03 and
               trial[k]["all"]["mota"]>=baseline[k]["all"]["mota"]-.05 and
               (trial[k]["all"]["switches"]-baseline[k]["all"]["switches"])/baseline[k]["all"]["sequences"]<=1
               for k in baseline):
            pick=i
    write(destination/"development.json",{"grid":grid,"best":best,"schedule":scheduling})
    write(destination/"selection.json",{"configs":configurations,"selected":selected,"interval":pick,
        "development_only":True,"fixtures_sha256":digest(folder/"manifest.json")})
    print(f"Development selection: {selected}, interval {pick}",flush=True)


def selected(folder,destination):
    selection=read(destination/"selection.json")
    if selection["fixtures_sha256"]!=digest(folder/"manifest.json"):
        raise ValueError("Fixture manifest changed after selection")
    return selection


def stage_holdout(folder,destination):
    choice=selected(folder,destination)
    corpus=samples(folder,"holdout")
    known={mode:score(corpus,TrackerConfig(**choice["configs"][mode]),1) for mode in MODES}
    options=TrackerConfig(**choice["configs"][choice["selected"]])
    value={i:(known[choice["selected"]] if i==1 else score(corpus,options,i)) for i in INTERVALS}
    write(destination/"holdout.json",{"strategy":known,"schedule":value,"selection":choice,
                                     "episodes_per_modality":len(corpus["video"]),"source_fps":FPS})


def get_peak():
    if os.name=="nt":
        class Counters(ctypes.Structure):
            _fields_=[("cb",wintypes.DWORD),("faults",wintypes.DWORD)]+[
                (name,ctypes.c_size_t) for name in ("peak","current","q1","q2","q3","q4","page","peak_page")]
        values=Counters()
        values.cb=ctypes.sizeof(values)
        kernel=ctypes.windll.kernel32.GetCurrentProcess
        kernel.restype=wintypes.HANDLE
        getter=ctypes.windll.psapi.GetProcessMemoryInfo
        getter.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        getter.restype=wintypes.BOOL
        if getter(kernel(),ctypes.byref(values),values.cb):
            return int(values.peak)
        return None
    import resource
    v=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v * (1 if sys.platform=="darwin" else 1024)


def measure(folder, config, interval, observe=None):
    started=perf_counter_ns()
    count,calls=0,0
    detector=GreenComponents()
    for label in TIMING_LABELS:
        value=process_video(folder/(label+".avi"),detector,config=config,interval=interval,observer=observe)
        if value["frames"]!=FRAMES or value["stop_reason"]!="eof":
            raise RuntimeError("A timing clip did not fully decode")
        count+=value["frames"]
        calls+=value["detector_calls"]
    return count,calls,(perf_counter_ns()-started)/1e6


def stage_timing(folder,destination, *, include_motion=False):
    sel=selected(folder,destination)
    strategy={key:(TrackerConfig(**sel["configs"][key]),1) for key in MODES}
    strategy.update({f"interval-{i}":(strategy[sel["selected"]][0],i) for i in INTERVALS[1:]})
    if include_motion:
        strategy.update({f"sort-interval-{i}":(strategy["sort"][0],i) for i in INTERVALS[1:]})
    logs={key:{"frame":[],"wall":[],"totals":Counter(),"count":0,"calls":0} for key in strategy}
    for cfg,interval in strategy.values():
        measure(folder,cfg,interval)
    rng=random.Random(320)
    for _ in range(3):
        order=list(strategy)
        rng.shuffle(order)
        for key in order:
            cfg,interval=strategy[key]
            row=logs[key]
            def observe(_frame,_observations,_results,event):
                row["totals"].update(event)
                row["frame"].append(event["wall"])
            count,calls,ms=measure(folder,cfg,interval,observe)
            row["count"]+=count
            row["calls"]+=calls
            row["wall"].append(ms)
    metrics={}
    for key,(cfg,interval) in strategy.items():
        child=[sys.executable,"-m","scripts.evaluation.benchmark_phase3","--stage","memory",
               "--clips",str(folder),"--destination",str(destination),"--arm",json.dumps(asdict(cfg)),
               "--interval",str(interval)]
        peak=json.loads(subprocess.check_output(child,cwd=ROOT,text=True))["peak_process_bytes"]
        row=logs[key]
        metrics[key]={"mode":cfg.mode,"interval":interval,"frames":row["count"],"detector_calls":row["calls"],
                      "processing_fps":1000*row["count"]/sum(row["wall"]),
                      "mean_run_ms":statistics.mean(row["wall"]),"run_ms":row["wall"],
                      "mean_frame_ms":statistics.mean(row["frame"]),
                      "p95_frame_ms":float(np.percentile(row["frame"],95)),
                      "exclusive_stage_mean_ms":{k:v/row["count"] for k,v in row["totals"].items()},
                      "isolated_peak_process_bytes":peak}
    hardware={"cpu":platform.processor(),"platform":platform.platform(),"python":platform.python_version(),
              "logical":os.cpu_count(),"opencv":cv2.__version__,"opencv_threads":cv2.getNumThreads(),
              "scipy":version("scipy"),"numpy":version("numpy"),
              "commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}
    if os.name=="nt":
        command=("$c=Get-CimInstance Win32_Processor; $o=Get-CimInstance Win32_OperatingSystem; "
                 "@{cpu=$c.Name;physical_cores=$c.NumberOfCores;logical_cores=$c.NumberOfLogicalProcessors;"
                 "ram_kib=$o.TotalVisibleMemorySize;free_kib=$o.FreePhysicalMemory;os=$o.Caption}|ConvertTo-Json -Compress")
        hardware["windows"]=json.loads(subprocess.check_output(["powershell","-NoProfile","-Command",command],text=True))
    filename="timing-final.json" if include_motion else "timing.json"
    write(destination/filename,{"metrics":metrics,"hardware":hardware,"source_fps":FPS,
                                     "width":WIDTH,"height":HEIGHT,"clips":TIMING_LABELS,"warmups":1,"repeats":3})


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("generate","development","holdout","timing","motion","memory"),required=True)
    parser.add_argument("--clips",type=Path,required=True)
    parser.add_argument("--destination",type=Path,required=True)
    parser.add_argument("--arm")
    parser.add_argument("--interval",type=int,default=1)
    args=parser.parse_args()
    if args.stage=="generate":
        generate(args.clips)
    elif args.stage=="memory":
        measure(args.clips,TrackerConfig(**json.loads(args.arm)),args.interval)
        print(json.dumps({"peak_process_bytes":get_peak()}))
    elif args.stage=="motion":
        folder,destination=args.clips.resolve(),args.destination.resolve()
        choice=selected(folder,destination)
        config=TrackerConfig(**choice["configs"]["sort"])
        corpus=samples(folder,"holdout")
        write(destination/"motion-schedule.json",{"selection_effect":False,
              "settings":asdict(config),"schedule":{i:score(corpus,config,i) for i in INTERVALS}})
        stage_timing(folder,destination,include_motion=True)
    else:
        args.destination.mkdir(parents=True,exist_ok=True)
        {"development":stage_development,"holdout":stage_holdout,"timing":stage_timing}[args.stage](
            args.clips.resolve(),args.destination.resolve())


if __name__=="__main__":
    main()
