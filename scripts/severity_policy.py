"""Decision policy for advisory severity scores; confidence is not a diagnosis guarantee."""
import math

SEVERITY_LABELS={1:'초기',2:'중기',3:'말기'}


def severity_payload(probability,predicted_index,classes,model_accuracy=None,metadata=None):
    """Unsupported stages abstain; never mask logits and force a different stage."""
    metadata=metadata or {};scope=metadata.get('severity_scope')
    risk=int(classes[predicted_index].rsplit('_',1)[1])
    if not scope or scope.get('mode')!='selective':
        return dict(level=SEVERITY_LABELS[risk],risk_code=risk,confidence=probability,
                    model_valid_accuracy=model_accuracy,**assess_severity(probability,predicted_index,metadata))
    stages=scope.get('stages',[]);stage=next((s for s in stages if s.get('risk')==risk),{})
    available=[s['risk'] for s in stages if s.get('enabled')]
    threshold=stage.get('threshold',1.01)
    finite=math.isfinite(probability) and 0<=probability<=1
    accepted=bool(stage.get('enabled') and finite and math.isfinite(threshold) and 0<=threshold<=1 and probability>=threshold)
    common=dict(available_risk_codes=available,excluded_risk_codes=[s['risk'] for s in stages if not s.get('enabled')],
                stage_validation_images=stage.get('calibration_images',0),stage_validation_groups=stage.get('calibration_groups',0))
    if accepted:
        return dict(level=SEVERITY_LABELS[risk],risk_code=risk,confidence=probability,model_valid_accuracy=model_accuracy,
                    status='supported',low_confidence=False,reason='scope_threshold_passed',confidence_calibrated=True,
                    confidence_threshold=threshold,**common)
    disabled=not stage.get('enabled')
    reasons=stage.get('reasons') or ['stage_not_validated']
    if disabled:
        message=('해당 중증도 단계의 판정 정확도가 충분히 검증되지 않았습니다.'
                 if 'stage_precision_not_validated' in reasons else '해당 중증도 단계를 뒷받침할 학습·검증 자료가 부족합니다.')
    else:message='중증도를 확정할 신뢰도가 부족합니다.'
    return dict(level='판정 불가',risk_code=None,confidence=None,model_valid_accuracy=None,
                status='unavailable' if disabled else 'abstained',low_confidence=True,
                reason=reasons[0] if disabled else 'below_scope_threshold',confidence_calibrated=False,
                message=message,
                **common)


def assess_severity(probability, predicted_index, metadata=None):
    """Only calibrated, sufficiently represented stages may clear the advisory flag.

    Legacy model-wide accuracy cannot validate an individual stage, and its old
    training summary does not necessarily describe the stored weights.
    """
    metadata = metadata or {}
    calibration = metadata.get("calibration") or {}
    support = calibration.get("stage_support") or []
    thresholds = calibration.get("thresholds") or []
    if predicted_index >= len(thresholds) or predicted_index >= len(support):
        return {"status": "advisory", "low_confidence": True,
                "reason": "uncalibrated_model", "confidence_calibrated": False}
    stage = support[predicted_index]
    enough = stage.get("support", 0) >= 10 and stage.get("groups", 0) >= 2
    threshold = thresholds[predicted_index]
    accepted = enough and math.isfinite(probability) and probability >= threshold and threshold <= 1
    return {"status": "supported" if accepted else "advisory", "low_confidence": not accepted,
            "reason": "calibration_threshold_passed" if accepted else
                      ("insufficient_stage_validation" if not enough else "below_calibrated_threshold"),
            "confidence_calibrated": True, "confidence_threshold": threshold,
            "stage_validation_images": stage.get("support", 0), "stage_validation_groups": stage.get("groups", 0)}
