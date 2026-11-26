import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from severity_policy import assess_severity,severity_payload


class SeverityPolicyTest(unittest.TestCase):
    def test_legacy_high_confidence_is_still_advisory(self):
        self.assertTrue(assess_severity(.999, 0)["low_confidence"])

    def test_rare_stage_cannot_become_supported_by_high_softmax(self):
        meta = {"calibration": {"thresholds": [.7], "stage_support": [{"support": 3, "groups": 1}]}}
        self.assertEqual(assess_severity(.99, 0, meta)["reason"], "insufficient_stage_validation")

    def test_supported_and_below_threshold(self):
        meta = {"calibration": {"thresholds": [.8], "stage_support": [{"support": 50, "groups": 3}]}}
        self.assertFalse(assess_severity(.85, 0, meta)["low_confidence"])
        self.assertTrue(assess_severity(.79, 0, meta)["low_confidence"])
        self.assertTrue(assess_severity(float("nan"), 0, meta)["low_confidence"])

    def test_disabled_stage_and_missing_stage(self):
        meta = {"calibration": {"thresholds": [1.01], "stage_support": [{"support": 50, "groups": 3}]}}
        self.assertTrue(assess_severity(1., 0, meta)["low_confidence"])
        self.assertTrue(assess_severity(.9, 2, meta)["low_confidence"])

    def scoped(self):
        return {'severity_scope':{'mode':'selective','stages':[
            {'risk':1,'enabled':True,'threshold':.8,'calibration_images':50,'calibration_groups':3},
            {'risk':2,'enabled':False,'threshold':1.01,'reasons':['insufficient_training_images']},
            {'risk':3,'enabled':True,'threshold':.9,'calibration_images':40,'calibration_groups':2}]}}

    def test_excluded_middle_never_becomes_early_even_when_early_is_available(self):
        out=severity_payload(.999,1,['15_1','15_2','15_3'],.9,self.scoped())
        self.assertIsNone(out['risk_code']);self.assertIsNone(out['confidence'])
        self.assertEqual(out['level'],'판정 불가');self.assertEqual(out['status'],'unavailable')
        self.assertEqual(out['available_risk_codes'],[1,3]);self.assertEqual(out['reason'],'insufficient_training_images')

    def test_scope_accepted_prediction_retains_original_stage_and_probability(self):
        out=severity_payload(.96,2,['8_1','8_2','8_3'],.8,self.scoped())
        self.assertEqual(out['risk_code'],3);self.assertEqual(out['confidence'],.96)
        self.assertFalse(out['low_confidence'])

    def test_scope_below_threshold_and_nonfinite_abstain(self):
        for confidence in (.79,float('nan')):
            out=severity_payload(confidence,0,['8_1','8_2','8_3'],.8,self.scoped())
            self.assertIsNone(out['risk_code']);self.assertTrue(out['low_confidence'])
            self.assertEqual(out['status'],'abstained')

    def test_legacy_model_keeps_existing_advisory_stage(self):
        out=severity_payload(.9,1,['18_1','18_2','18_3'],.7,{})
        self.assertEqual(out['risk_code'],2);self.assertEqual(out['level'],'중기')
        self.assertEqual(out['status'],'advisory')


if __name__ == "__main__":
    unittest.main()
