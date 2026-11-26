"""Joint whole-photo / lesion encoder with ordered severity probabilities."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from severity_runtime import feature_extractor,image_transform


class DualViewSeverity(nn.Module):
    is_dual_view=True

    def __init__(self,architecture='convnext_tiny',diseases=1,hidden=256,pretrained=False,roi_size=384,whole_size=224):
        super().__init__();self.roi_size=roi_size;self.whole_size=whole_size;self.architecture=architecture
        self.backbone,dimension=feature_extractor(architecture,pretrained)
        self.fusion=nn.Sequential(nn.LayerNorm(dimension*2+4),nn.Linear(dimension*2+4,hidden),nn.GELU(),nn.Dropout(.25))
        self.global_score=nn.Linear(hidden,1);self.residual_score=nn.Linear(hidden,diseases)
        self.categorical=nn.Linear(hidden,diseases*3)
        self.first=nn.Parameter(torch.full((diseases,),-1.))
        self.gap=nn.Parameter(torch.full((diseases,),math.log(math.expm1(2.))))
        self.head_mix=1.;self.flip_tta=True
        nn.init.normal_(self.global_score.weight,std=.01);nn.init.zeros_(self.global_score.bias)
        nn.init.zeros_(self.residual_score.weight);nn.init.zeros_(self.residual_score.bias)

    def from_features(self,roi,whole,geometry,disease=None):
        h=self.fusion(torch.cat([roi,whole,geometry],1))
        if disease is None:disease=torch.zeros(len(h),device=h.device,dtype=torch.long)
        score=(self.global_score(h).squeeze(1)+self.residual_score(h)[torch.arange(len(h),device=h.device),disease]).float()
        gap=F.softplus(self.gap[disease]).clamp_min(1e-5)
        a=score-self.first[disease];b=a-gap
        logp=torch.stack([F.logsigmoid(-a),F.logsigmoid(a)+F.logsigmoid(-b)+torch.log(-torch.expm1(-gap)),F.logsigmoid(b)],1)
        cat=self.categorical(h).view(len(h),-1,3)[torch.arange(len(h),device=h.device),disease].float()
        return logp,cat,score,torch.stack([a,b],1)

    def forward(self,roi,whole,geometry,disease=None):
        return self.from_features(self.backbone(roi),self.backbone(whole),geometry,disease)

    @torch.inference_mode()
    def predict_image(self,image,box,padding=.05,cache=None):
        device=next(self.parameters()).device
        x,y,xx,yy=box;px,py=(xx-x)*padding,(yy-y)*padding
        patch=image.crop((max(0,int(x-px)),max(0,int(y-py)),min(image.width,int(xx+px)),min(image.height,int(yy+py))))
        r=image_transform(self.roi_size)(patch).unsqueeze(0).to(device)
        geometry=torch.tensor([[(xx-x)/image.width,(yy-y)/image.height,(xx-x)*(yy-y)/(image.width*image.height),math.log(max(xx-x,1)/max(yy-y,1))/3]],device=device)
        key=('dual_whole_features',id(self))
        features=cache.get(key) if cache is not None else None
        if features is None:
            w=image_transform(self.whole_size)(image).unsqueeze(0).to(device)
            features=[self.backbone(w)]
            if self.flip_tta:features.append(self.backbone(w.flip(-1)))
            if cache is not None:cache[key]=features
        outputs=[]
        for i,wf in enumerate(features):
            rf=self.backbone(r if i==0 else r.flip(-1));ordinal,cat,_,_=self.from_features(rf,wf,geometry)
            outputs.append(self.head_mix*ordinal.exp()+(1-self.head_mix)*cat.softmax(1))
        return torch.stack(outputs).mean(0).clamp_min(1e-7).log()[0]
