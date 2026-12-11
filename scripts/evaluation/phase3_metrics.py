"""Trajectory metrics with explicit CLEAR-style localization and global IDF1."""
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from video_tracking.association import assign, iou_matrix


class SequenceMetrics:
    def __init__(self):
        self.count = Counter()
        self.identity = Counter()
        self.gt_ids = set()
        self.output_ids = set()
        self.matched_gt = set()
        self.matched_ids = set()
        self.previous = {}
        self.last_match = {}
        self.unmatched_after_match = set()
        self.pair_history = []
        self.iou_sum = 0.0

    def frame(self, gt, tracks, detections):
        ids = list(gt)
        self.gt_ids.update(ids)
        self.output_ids.update(t.track_id for t in tracks)
        self.count.update(gt=len(gt), outputs=len(tracks))
        score = iou_matrix(list(gt.values()),[t.box for t in tracks])
        # ID metrics use potential trajectory overlaps, including valid pairs
        # that lose the frame-level association.
        for i,j in zip(*np.where(score>=.50)):
            self.identity[ids[i],tracks[j].track_id] += 1
        # Maintain immediately previous geometrically valid assignments before
        # assigning the remaining boxes, as in CLEAR-style continuity.
        steps, left, right = [], set(range(len(ids))), set(range(len(tracks)))
        columns = {t.track_id:j for j,t in enumerate(tracks)}
        for i, identity in enumerate(ids):
            j = columns.get(self.previous.get(identity))
            if j is not None and score[i,j]>=.50:
                steps.append((i,j))
                left.remove(i)
                right.remove(j)
        ixs,jxs = sorted(left),sorted(right)
        assigned, _, _ = assign(score[np.ix_(ixs,jxs)],.50)
        steps.extend((ixs[i],jxs[j]) for i,j in assigned)
        self.count["tp"] += len(steps)
        self.count["fn"] += len(gt)-len(steps)
        self.count["fp"] += len(tracks)-len(steps)
        paired = {}
        for i,j in steps:
            label, prediction = ids[i], tracks[j]
            tracked = prediction.track_id
            paired[label] = tracked
            self.matched_gt.add(label)
            self.matched_ids.add(tracked)
            self.iou_sum += score[i,j]
            self.count["matched_predicted"] += not prediction.observed
            if label in self.last_match:
                self.count["association_transitions"] += 1
                self.count["switches"] += self.last_match[label] != tracked
            if label in self.unmatched_after_match:
                self.count["fragmentations"] += 1
                self.unmatched_after_match.remove(label)
            self.last_match[label] = tracked
        missing = set(ids)-set(paired)
        self.unmatched_after_match.update(missing & set(self.last_match))
        self.unmatched_after_match.intersection_update(ids)
        self.previous = paired
        self.pair_history.append(paired)
        used = {j for _,j in steps}
        self.count["unmatched_predicted"] += sum(not t.observed for j,t in enumerate(tracks) if j not in used)
        if detections is None:
            self.count["missed_on_skipped_frame"] += len(missing)
        else:
            candidate = iou_matrix(list(gt.values()),[d.box for d in detections if d.score>=.25])
            detectable = {ids[i] for i,_ in zip(*np.where(candidate>=.50))}
            self.count["miss_with_detector_candidate"] += len(missing & detectable)
            self.count["miss_without_detector_candidate"] += len(missing-detectable)
            raw, raw_missing, raw_extra = assign(candidate,.50)
            self.count.update(detector_tp=len(raw),detector_fn=len(raw_missing),detector_fp=len(raw_extra))

    def totals(self, occlusions=()):
        labels, outputs = sorted(self.gt_ids),sorted(self.output_ids)
        matrix = np.array([[self.identity[i,j] for j in outputs] for i in labels]).reshape(len(labels),len(outputs))
        row,col = linear_sum_assignment(matrix,maximize=True)
        out = self.count.copy()
        out["idtp"] = int(matrix[row,col].sum())
        out["iou_sum"] = self.iou_sum
        out["false_positive_tracks"] = len(self.output_ids-self.matched_ids)
        out["never_matched_objects"] = len(self.gt_ids-self.matched_gt)
        for identity,start,end in occlusions:
            last = [r[identity] for r in self.pair_history[max(0,start-5):start] if identity in r]
            first = [r[identity] for r in self.pair_history[end:min(end+5,len(self.pair_history))] if identity in r]
            out["occlusion_events"] += 1
            out["pre_occlusion_matched"] += bool(last)
            out["post_occlusion_matched"] += bool(first)
            out["same_id_recoveries"] += bool(last and first and last[-1]==first[0])
        return out


def summary(count):
    gt, outputs, hits = count["gt"],count["outputs"],count["idtp"]
    switches = count["switches"]
    transitions = count["association_transitions"]
    return {**dict(count), "idtp":hits,"idfp":outputs-hits,"idfn":gt-hits,
            "idf1":2*hits/(gt+outputs) if gt+outputs else None,
            "mota":1-(count["fp"]+count["fn"]+switches)/gt if gt else None,
            "mean_matched_iou":count["iou_sum"]/count["tp"] if count["tp"] else None,
            "association_continuity":1-switches/transitions if transitions else None,
            "hota":None}
