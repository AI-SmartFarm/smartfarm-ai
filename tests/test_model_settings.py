import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from model_settings import model_settings


class ModelSettingsTest(unittest.TestCase):
    def test_existing_install_without_config_keeps_legacy_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg=model_settings(temp)
            self.assertEqual(cfg['model_version'],'rfdetr-v5_severity-v2')
            self.assertEqual(Path(cfg['severity_dir']),Path(temp)/'models/severity-v2')

    def test_relative_paths_resolve_against_service_not_current_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'models').mkdir()
            (root/'models/model_config.json').write_text(json.dumps(dict(severity_dir='models/severity-v4',
                model_version='rfdetr-v6_severity-v4',resolution=640)),encoding='utf-8')
            cfg=model_settings(root)
            self.assertEqual(Path(cfg['severity_dir']),root/'models/severity-v4')
            self.assertEqual(cfg['model_version'],'rfdetr-v6_severity-v4')
            self.assertTrue(Path(cfg['knowledge_path']).is_absolute())


if __name__=='__main__':unittest.main()
