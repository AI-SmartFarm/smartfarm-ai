import sys
import copy
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from severity_runtime import OrderedHead,KernelHead,FlipAverage,ProbabilityEnsemble,classifier,load_checkpoint
from severity_runtime import FrozenFeatures
from severity_runtime import SpatialEnsemble,spatial_logits,image_transform
from severity_runtime import SpatialLogitAdjustment,severity_decision
from PIL import Image,ImageDraw


class SeverityRuntimeTest(unittest.TestCase):
    def test_stage_bias_changes_decision_without_reprocessing_member(self):
        class Fixed(nn.Module):
            input_size=8;input_view='roi'
            def __init__(self):super().__init__();self.register_buffer('logits',torch.tensor([2.,1.8,-1.]));self.calls=0
            def forward(self,x):self.calls+=1;return self.logits[None].expand(len(x),-1)
        member=Fixed();model=SpatialLogitAdjustment(member,2.,[0.,.3,0.]);image=Image.new('RGB',(20,20),'green');cache={}
        actual=spatial_logits(model,image,[0,0,20,20],cache=cache)
        self.assertTrue(torch.allclose(actual,member.logits/2+torch.tensor([0.,.3,0.])))
        self.assertEqual(int(actual.argmax()),1)
        spatial_logits(model,image,[0,0,20,20],cache=cache);self.assertEqual(member.calls,1)

    def test_ordinal_decisions_keep_actual_selected_probability(self):
        probabilities=torch.tensor([.4,.35,.25])
        self.assertEqual(severity_decision(probabilities),0)
        meta={'calibration':{'decision_rule':'posterior_median'}}
        self.assertEqual(severity_decision(probabilities,meta),1)
        self.assertAlmostEqual(float(probabilities[1]),.35,places=6)
        self.assertEqual(severity_decision(torch.tensor([.1,.1,.8]),meta),2)

    def frozen_checkpoint(self):
        torch.set_num_threads(2);torch.manual_seed(20261106)
        net=FrozenFeatures(['resnet18']).eval()
        return dict(architecture='frozen_features',feature_architectures=['resnet18'],head_kind='linear',
                    model_state=net.state_dict(),classes=['18_1','18_2','18_3'],input_size=32)

    def test_exact_backbones_share_storage_but_keep_independent_heads_and_predictions(self):
        a=self.frozen_checkpoint();b=copy.deepcopy(a);b['model_state']['head.bias']+=torch.tensor([1.,0.,-1.])
        independent=load_checkpoint(b);pool={};left=load_checkpoint(a,backbone_pool=pool);right=load_checkpoint(b,backbone_pool=pool)
        self.assertIs(left.backbones[0],right.backbones[0]);self.assertIsNot(left.head,right.head)
        x=torch.randn(1,3,32,32)
        with torch.no_grad():
            self.assertTrue(torch.allclose(right(x),independent(x),atol=1e-6))
            self.assertFalse(torch.allclose(left(x),right(x)))

    def test_batchnorm_buffers_are_part_of_shared_backbone_identity(self):
        a=self.frozen_checkpoint();b=copy.deepcopy(a);b['model_state']['backbones.0.bn1.running_mean']+=.5
        pool={};left=load_checkpoint(a,backbone_pool=pool);right=load_checkpoint(b,backbone_pool=pool)
        self.assertIsNot(left.backbones[0],right.backbones[0])
        self.assertTrue(torch.equal(left.backbones[0].bn1.running_mean,a['model_state']['backbones.0.bn1.running_mean']))

    def test_pooling_does_not_hide_missing_head_weights(self):
        ck=self.frozen_checkpoint();del ck['model_state']['head.bias']
        with self.assertRaises(RuntimeError):load_checkpoint(ck,backbone_pool={})

    def test_spatial_ensemble_sees_whole_photo_and_roi_at_their_own_sizes(self):
        class ColorMean(nn.Module):
            def __init__(self,view,size):
                super().__init__();self.input_view=view;self.input_size=size
                self.register_buffer('reference',torch.tensor(0.));self.last_shape=None
            def forward(self,x):self.last_shape=tuple(x.shape);return x.mean((2,3))
        image=Image.new('RGB',(40,20),'green');ImageDraw.Draw(image).rectangle([0,0,19,19],fill='red')
        whole,roi=ColorMean('whole',16),ColorMean('roi',8)
        net=SpatialEnsemble([whole,roi],[.6,.4],[2.,1.])
        actual=spatial_logits(net,image,[0,0,20,20],padding=0).exp()
        whole_logits=image_transform(16)(image).mean((1,2))
        roi_logits=image_transform(8)(image.crop((0,0,20,20))).mean((1,2))
        expected=.6*(whole_logits/2).softmax(0)+.4*roi_logits.softmax(0)
        self.assertTrue(torch.allclose(actual,expected,atol=1e-6))
        self.assertFalse(torch.allclose(whole_logits,roi_logits))
        self.assertEqual(whole.last_shape,(1,3,16,16));self.assertEqual(roi.last_shape,(1,3,8,8))

    def test_kernel_head_does_not_favor_more_prototypes(self):
        head=KernelHead(2,6)
        head.prototypes.copy_(torch.tensor([[1.,0.]]*6));head.labels.copy_(torch.tensor([0,1,1,2,2,2]))
        probabilities=head(torch.tensor([[1.,0.]])).softmax(1)
        self.assertTrue(torch.allclose(probabilities,torch.full((1,3),1/3),atol=1e-6))

    def test_kernel_head_missing_stage_has_finite_logits(self):
        head=KernelHead(2,2)
        head.prototypes.copy_(torch.eye(2));head.labels.copy_(torch.tensor([0,1]))
        logits=head(torch.eye(2))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.all(logits.argmax(1)!=2))

    def test_ordinal_distribution_is_normalized_and_ordered(self):
        h=OrderedHead(1)
        with torch.no_grad():h.score.weight.fill_(1);h.score.bias.zero_()
        x=torch.tensor([[-100.],[-1.],[0.],[1.],[100.]])
        logp=h(x);p=logp.exp()
        self.assertTrue(torch.isfinite(logp).all())
        self.assertTrue(torch.allclose(p.sum(1),torch.ones(5),atol=1e-6))
        expected=(p*torch.arange(3)).sum(1)
        self.assertTrue(torch.all(expected[1:]>=expected[:-1]))
        (-logp[0,2]-logp[-1,0]).backward()
        self.assertTrue(torch.isfinite(h.score.weight.grad).all())

    def test_legacy_checkpoint_preserves_prediction(self):
        torch.set_num_threads(2);torch.manual_seed(11)
        net=classifier('resnet18').eval()
        ck=dict(model_state=net.state_dict(),classes=['3_1','3_2','3_3'])
        loaded=load_checkpoint(ck)
        x=torch.randn(1,3,64,64)
        with torch.no_grad():self.assertTrue(torch.allclose(net(x),loaded(x),atol=1e-6))
        self.assertEqual(loaded.input_size,224)

    def test_probability_ensemble_uses_weights_and_temperatures(self):
        class Fixed(nn.Module):
            input_size=8
            def __init__(self,logits):super().__init__();self.register_buffer('logits',torch.tensor(logits))
            def forward(self,x):return self.logits[None,:].expand(len(x),-1)
        a,b=Fixed([3.,1.,0.]),Fixed([0.,1.,3.])
        net=ProbabilityEnsemble([a,b],[.25,.75],[2.,1.],8)
        actual=net(torch.zeros(1,3,8,8)).exp()[0]
        expected=.25*(a.logits/2).softmax(0)+.75*b.logits.softmax(0)
        self.assertTrue(torch.allclose(actual,expected))

    def test_flip_average_undoes_view_bias_in_logits(self):
        class Left(nn.Module):
            def forward(self,x):return torch.stack([x[:,:,:,0].mean((1,2)),x[:,:,:,-1].mean((1,2))],1)
        x=torch.zeros(1,3,4,4);x[:,:,:,0]=1
        out=FlipAverage(Left(),True)(x)
        self.assertTrue(torch.allclose(out,torch.tensor([[.5,.5]])))


if __name__=='__main__':unittest.main()
