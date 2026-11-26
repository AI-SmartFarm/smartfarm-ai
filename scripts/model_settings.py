"""Portable local model-set defaults; explicit API environment overrides still win."""
import json
from pathlib import Path


def model_settings(root=None):
    root=Path(root) if root is not None else Path(__file__).resolve().parents[1]
    config=dict(detector_path='models/rfdetr-s-synthetic-v5/last_ema.pth',
        categories_path='models/rfdetr-s-synthetic-v5/categories.json',severity_dir='models/severity-v2',
        knowledge_path='data/disease_knowledge.json',resolution=640,model_version='rfdetr-v5_severity-v2')
    path=root/'models/model_config.json'
    if path.exists():
        saved=json.loads(path.read_text(encoding='utf-8'))
        config.update({k:saved[k] for k in config if k in saved})
    for key in ('detector_path','categories_path','severity_dir','knowledge_path'):
        value=Path(config[key])
        config[key]=str(value if value.is_absolute() else root/value)
    return config
