"""Core disease-diagnosis pipeline, shared by the CLI (full_pipeline.py) and the HTTP API (api.py):
  1. RF-DETR-Small detects & classifies the lesion (5 crops, 14 classes)
  2. Predictions are restricted to the crop the farm actually grows
  3. Each disease is graded early/mid/late using its calibrated ROI / whole-photo classifier
  4. Cause/symptoms/prevention principles come from the static knowledge base
"""
import json
import hashlib
import math
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.ops import batched_nms

from rfdetr import RFDETRSmall
from severity_policy import severity_payload
from detection_policy import apply_detection_policy
from severity_runtime import load_checkpoint, image_transform, spatial_logits, add_stage_agreement, severity_decision
from box_policy import apply_box_policy

CROPS = ["pepper", "strawberry", "lettuce", "cucumber", "tomato"]
SEVERITY_LABEL = {1: "초기", 2: "중기", 3: "말기"}


def deduplicate(dets, iou_threshold=0.5):
    """RF-DETR emits several queries per lesion, so the same spot is reported repeatedly."""
    kept = []
    for d in sorted(dets, key=lambda d: -d["confidence"]):
        x0, y0, x1, y1 = d["bbox"]
        for k in kept:
            kx0, ky0, kx1, ky1 = k["bbox"]
            iw = max(0.0, min(x1, kx1) - max(x0, kx0))
            ih = max(0.0, min(y1, ky1) - max(y0, ky0))
            inter = iw * ih
            union = (x1 - x0) * (y1 - y0) + (kx1 - kx0) * (ky1 - ky0) - inter
            if union > 0 and inter / union > iou_threshold:
                break
        else:
            kept.append(d)
    return kept


def detect(detector, image, threshold, tiles, flip_tta=True):
    """Full-frame pass, plus (when tiles > 1) overlapping tiles so that small lesions in wide shots are seen at
    a usable scale. Detections from all passes are merged with class-wise NMS. Returns (xyxy, class_id, conf) lists.
    flip_tta adds a horizontally mirrored full-frame pass. Its benefit must be
    checked on the deployment camera; historical image-level scores are not box AP."""
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("threshold must be finite and in (0, 1]")
    if isinstance(tiles, bool) or not isinstance(tiles, int) or not 1 <= tiles <= 4:
        raise ValueError("tiles must be an integer in [1, 4]")
    boxes, cids, confs = [], [], []
    if flip_tta:
        w = image.size[0]
        d = detector.predict(image.transpose(Image.FLIP_LEFT_RIGHT), threshold=threshold)
        for box, cid, conf in zip(d.xyxy, d.class_id, d.confidence):
            boxes.append([w - box[2], box[1], w - box[0], box[3]])
            cids.append(int(cid)); confs.append(float(conf))
    passes = [(image, 0, 0)]
    if tiles > 1:
        w, h = image.size
        tw, th = w / tiles * 1.25, h / tiles * 1.25          # 25% overlap between neighbouring tiles
        sx = (w - tw) / (tiles - 1)
        sy = (h - th) / (tiles - 1)
        for a in range(tiles):
            for b in range(tiles):
                ox, oy = int(a * sx), int(b * sy)
                passes.append((image.crop((ox, oy, ox + int(tw), oy + int(th))), ox, oy))
    for img, ox, oy in passes:
        d = detector.predict(img, threshold=threshold)
        for box, cid, conf in zip(d.xyxy, d.class_id, d.confidence):
            boxes.append([box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy])
            cids.append(int(cid)); confs.append(float(conf))
    # Invalid/out-of-frame predictions must not create empty severity crops.
    valid = []
    for box, cid, conf in zip(boxes, cids, confs):
        if not all(math.isfinite(float(v)) for v in (*box, conf)):
            continue
        x, y, xx, yy = box
        box = [max(0., min(image.width, float(x))), max(0., min(image.height, float(y))),
               max(0., min(image.width, float(xx))), max(0., min(image.height, float(yy)))]
        if box[2] - box[0] >= 1 and box[3] - box[1] >= 1:
            valid.append((box, cid, conf))
    if not valid:
        return [], [], []
    boxes, cids, confs = map(list, zip(*valid))
    keep = batched_nms(torch.tensor(boxes, dtype=torch.float32), torch.tensor(confs), torch.tensor(cids), 0.5).tolist()
    return [boxes[k] for k in keep], [cids[k] for k in keep], [confs[k] for k in keep]


def load_severity_models(severity_dir, device):
    """One versioned checkpoint per disease code (model_{code}.pt, 3 classes each). A single 27-way model across all
    9 diseases mixes unrelated stages. Historical training summaries must be
    remeasured against the actual stored weights. Returns
    {code: (model, classes, valid_accuracy)}; diseases without a model file are simply not graded."""
    if severity_dir is None or not Path(severity_dir).is_dir():
        return {}
    loaded = {};backbone_pool={}
    scope_path=Path(severity_dir)/'_severity_scope.json'
    scopes=json.loads(scope_path.read_text(encoding='utf-8')) if scope_path.exists() else {}
    for path in sorted(Path(severity_dir).glob("model_*.pt")):
        code = int(path.stem.split("_")[1])
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        model = load_checkpoint(ckpt,backbone_pool=backbone_pool).to(device).eval()
        if str(code) in scopes:model.severity_metadata['severity_scope']=scopes[str(code)]
        # Legacy summaries can describe an earlier epoch than the stored weights.
        # Do not present their reported best_acc as a verified checkpoint accuracy.
        accuracy=ckpt.get('validation_accuracy')
        support=ckpt.get('calibration',{}).get('stage_support')
        # Ten early-only photos must not appear in the API as "100% severity accuracy".
        if support is not None and (len(support)!=3 or any(s.get('support',0)<10 for s in support)):accuracy=None
        loaded[code] = (model, ckpt["classes"], accuracy)
    return loaded


class DiagnosisPipeline:
    """Loads the detector, per-disease severity classifiers, and knowledge base once, then serves diagnose() calls.
    Instantiate a single instance and reuse it (CLI: one call; API: one instance for the process lifetime) —
    RF-DETR weight loading takes several seconds and should not happen per-request."""

    def __init__(self, detector_path, categories_path, knowledge_path,
                 severity_dir=None, resolution=640):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with open(knowledge_path, encoding="utf-8") as f:
            self.knowledge = json.load(f)
        with open(categories_path, encoding="utf-8") as f:
            categories = json.load(f)
        # rfdetr returns 0-indexed class ids, i.e. (coco_category_id - 1)
        self.class_names = {v["id"] - 1: v["name"] for v in categories.values()}

        self.detector = RFDETRSmall(pretrain_weights=detector_path, resolution=resolution,
                                   num_classes=len(self.class_names))
        self.severity_models = load_severity_models(severity_dir, self.device)
        policy_path=Path(severity_dir)/'_box_policy.json' if severity_dir else None
        self.box_policy=json.loads(policy_path.read_text(encoding='utf-8')) if policy_path and policy_path.exists() else {}
        detection_policy_path=Path(severity_dir)/'_detection_policy.json' if severity_dir else None
        self.detection_policy=json.loads(detection_policy_path.read_text(encoding='utf-8')) if detection_policy_path and detection_policy_path.exists() else {}
        if self.detection_policy:
            with open(detector_path,'rb') as checkpoint:
                if hashlib.file_digest(checkpoint,'sha256').hexdigest()!=self.detection_policy['detector_sha256']:
                    raise ValueError('Disease operating point does not match detector checkpoint')
            if resolution!=self.detection_policy.get('resolution',resolution):
                raise ValueError('Disease operating point does not match detector resolution')
        self.severity_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.severity_transforms = {224: self.severity_tf}

    def diagnose(self, image: Image.Image, crop: str, threshold: float = 0.15, tiles: int = 1) -> dict:
        if crop not in CROPS:
            raise ValueError(f"unknown crop '{crop}', expected one of {CROPS}")

        image = image.convert("RGB")
        boxes, cids, confs = detect(self.detector, image, threshold, tiles)

        candidates = []
        for box, cid, conf in zip(boxes, cids, confs):
            cls_name = self.class_names.get(int(cid))
            if cls_name is None or not cls_name.startswith(f"{crop}_"):
                continue
            candidates.append({"class": cls_name, "confidence": float(conf), "bbox": [float(v) for v in box]})

        results = [];context_cache={}
        candidates=deduplicate(candidates)
        if threshold==self.detection_policy.get('score_threshold',.15) and tiles==self.detection_policy.get('tiles',1):
            candidates=apply_detection_policy(candidates,self.detection_policy)
        for name,rule in self.box_policy.items():
            if rule.get('mode')=='stage_agreement':
                code=int(name.rsplit('_disease',1)[1])
                group=[d for d in candidates if d['class']==name]
                if group and code in self.severity_models:add_stage_agreement(self.severity_models[code][0],image,group,context_cache)
        for entry in apply_box_policy(candidates,self.box_policy):
            cls_name = entry["class"]
            entry.pop('stage_agreement',None)
            if not cls_name.endswith("_normal"):
                code = int(cls_name.rsplit("_disease", 1)[1])
                if code in self.severity_models:
                    severity_model, severity_classes, model_acc = self.severity_models[code]
                    with torch.no_grad():
                        metadata = getattr(severity_model, "severity_metadata", {})
                        temperature = metadata.get("calibration", {}).get("temperature", 1.)
                        probs = torch.softmax(spatial_logits(severity_model,image,entry['bbox'],cache=context_cache) / temperature, dim=0)
                        pred_idx = severity_decision(probs,metadata)
                    entry['severity']=severity_payload(float(probs[pred_idx]),pred_idx,severity_classes,model_acc,metadata)

                info = self.knowledge.get(str(code))
                if info:
                    entry["diagnosis"] = {
                        "name_kr": info["name_kr"],
                        "name_en": info["name_en"],
                        "cause": info["cause"],
                        "symptoms": info["symptoms"],
                        "prevention_principles": info["prevention_principles"],
                        "sources": info["sources"],
                    }
                    for k in ("evidence_level", "note"):
                        if k in info:
                            entry["diagnosis"][k] = info[k]
                else:
                    entry["diagnosis"] = {"note": f"질병코드 {code}의 방제 정보가 지식베이스에 없습니다."}

            results.append(entry)

        if not results:
            return {"result": "no_detection", "crop": crop, "message": "병징을 찾지 못했습니다 (threshold 미달)"}

        return {
            "result": "detected",
            "crop": crop,
            "disclaimer": self.knowledge.get("_disclaimer"),
            "detections": sorted(results, key=lambda r: -r["confidence"]),
        }
