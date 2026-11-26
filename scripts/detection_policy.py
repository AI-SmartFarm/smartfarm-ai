"""A calibration-selected operating point for competing healthy/disease proposals."""


def apply_detection_policy(entries,policy=None):
    if not policy or policy.get('mode')!='normal_competition':return entries
    normal=max((d['confidence'] for d in entries if d['class'].endswith('_normal')),default=0.)
    disease=max((d['confidence'] for d in entries if not d['class'].endswith('_normal')),default=0.)
    if normal>=policy['normal_min'] and disease<normal*policy['disease_normal_ratio']:
        return [d for d in entries if d['class'].endswith('_normal')]
    return entries
