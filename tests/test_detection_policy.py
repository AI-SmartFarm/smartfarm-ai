import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from detection_policy import apply_detection_policy


class DetectionPolicyTest(unittest.TestCase):
    def setUp(self):self.policy=dict(mode='normal_competition',normal_min=.6,disease_normal_ratio=.75)
    def test_strong_normal_rejects_weak_rival_without_changing_normal_score(self):
        rows=[dict(**{'class':'tomato_normal'},confidence=.9,bbox=[0,0,10,10]),dict(**{'class':'tomato_disease18'},confidence=.2,bbox=[0,0,5,5])]
        output=apply_detection_policy(rows,self.policy)
        self.assertEqual(output,[rows[0]]);self.assertEqual(len(rows),2)
    def test_missing_or_weak_normal_cannot_hide_disease(self):
        for normal in (None,.5):
            rows=[dict(**{'class':'tomato_disease18'},confidence=.3)]
            if normal:rows.append(dict(**{'class':'tomato_normal'},confidence=normal))
            self.assertIs(apply_detection_policy(rows,self.policy),rows)
    def test_strong_disease_and_legacy_output_remain_intact(self):
        rows=[dict(**{'class':'tomato_normal'},confidence=.9),dict(**{'class':'tomato_disease18'},confidence=.8)]
        self.assertIs(apply_detection_policy(rows,self.policy),rows)
        self.assertIs(apply_detection_policy(rows,{}),rows)


if __name__=='__main__':unittest.main()
