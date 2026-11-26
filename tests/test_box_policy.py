import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from box_policy import choose_box,apply_box_policy


class BoxPolicyTest(unittest.TestCase):
    def test_refinement_preserves_labels_scores_and_distinct_regions(self):
        entries=[dict(**{'class':'lettuce_disease9'},confidence=.9,bbox=[0,0,10,10]),
                 dict(**{'class':'lettuce_disease9'},confidence=.8,bbox=[20,20,40,40]),
                 dict(**{'class':'lettuce_normal'},confidence=.95,bbox=[0,0,50,50])]
        before=copy.deepcopy(entries)
        result=apply_box_policy(entries,{'lettuce_disease9':dict(mode='largest',ratio=.75)})
        self.assertEqual(entries,before)
        self.assertEqual([(d['class'],d['confidence']) for d in result],[(d['class'],d['confidence']) for d in entries])
        self.assertEqual(result[0]['bbox'],[20,20,40,40])
        self.assertEqual(result[0]['bbox_source_confidence'],.8)
        self.assertEqual(sorted(d['bbox'] for d in result),sorted(d['bbox'] for d in entries))
        self.assertEqual(result[2],entries[2])

    def test_agreement_cannot_promote_a_weak_detection(self):
        rows=[dict(confidence=.9,bbox=[0,0,10,10],stage_agreement=.1),
              dict(confidence=.85,bbox=[10,0,20,10],stage_agreement=.9),
              dict(confidence=.2,bbox=[20,0,30,10],stage_agreement=1.)]
        selected=choose_box(rows,dict(mode='stage_agreement',ratio=.9,alpha=.5))
        self.assertIs(selected,rows[1])
        self.assertIs(choose_box(rows,dict(mode='baseline')),rows[0])

    def test_forest_refinement_preserves_detector_scores_and_other_classes(self):
        tree=dict(feature=[2,-2,-2],threshold=[.5,-2.,-2.],left=[1,-1,-1],right=[2,-1,-1],value=[0.,.2,.8])
        rows=[dict(**{'class':'strawberry_disease7'},confidence=.95,bbox=[0,0,10,10]),
              dict(**{'class':'strawberry_disease7'},confidence=.9,bbox=[0,0,30,30]),
              dict(**{'class':'strawberry_normal'},confidence=.8,bbox=[0,0,40,40])]
        output=apply_box_policy(rows,{'strawberry_disease7':dict(mode='forest_rank',ratio=.75,trees=[tree])})
        self.assertEqual(output[0]['bbox'],[0,0,30,30])
        self.assertEqual(output[0]['confidence'],.95)
        self.assertEqual(output[0]['bbox_source_confidence'],.9)
        self.assertEqual(output[2],rows[2]);self.assertEqual(rows[0]['bbox'],[0,0,10,10])


if __name__=='__main__':unittest.main()
