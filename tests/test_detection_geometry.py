import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from diagnosis_pipeline import detect


class FakeDetector:
    def __init__(self, passes):
        self.passes = iter(passes)

    def predict(self, image, threshold):
        boxes, scores = next(self.passes)
        return SimpleNamespace(xyxy=boxes, class_id=[0] * len(boxes), confidence=scores)


class DetectionGeometryTest(unittest.TestCase):
    def test_mirror_maps_back_and_merges_same_object(self):
        # Mirrored object x=70..90 is x=10..30 in the original 100px image.
        model = FakeDetector([([[70, 10, 90, 30]], [.9]), ([[10, 10, 30, 30]], [.8])])
        boxes, ids, scores = detect(model, Image.new('RGB', (100, 80)), .15, 1)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0], [10., 10., 30., 30.])
        self.assertAlmostEqual(scores[0], .9)

    def test_invalid_boxes_do_not_reach_severity_cropping(self):
        model = FakeDetector([([[-10, -10, 20, 30], [2, 2, 2, 10], [float('nan'), 0, 5, 5]], [.8, .9, 1.])])
        boxes, _, _ = detect(model, Image.new('RGB', (100, 80)), .15, 1, flip_tta=False)
        self.assertEqual(boxes, [[0., 0., 20., 30.]])

    def test_invalid_runtime_options(self):
        for threshold, tiles in [(float('nan'), 1), (0, 1), (.15, 0), (.15, 5)]:
            with self.subTest(threshold=threshold, tiles=tiles), self.assertRaises(ValueError):
                detect(FakeDetector([]), Image.new('RGB', (10, 10)), threshold, tiles)


if __name__ == '__main__':
    unittest.main()
