"""Severity heads on the already fine-tuned disease detector's frozen patch features."""
import torch
from torch import nn
from torch.nn import functional as F
from rfdetr.models.backbone.dinov2 import DinoV2
from severity_runtime import OrderedHead,image_transform


def pooled_patch_features(encoder,images):
    parts=[]
    for feature in encoder(images):
        parts.extend([F.normalize(feature.mean((2,3)),dim=1),F.normalize(feature.std((2,3),unbiased=False),dim=1)])
    return torch.cat(parts,1)


class DinoSeverity(nn.Module):
    is_dual_view=True

    def __init__(self,encoder_config,feature_dimension,head_kind='linear',feature_view='dual',input_size=320,encoder=None):
        super().__init__();self.encoder=encoder if encoder is not None else DinoV2(**encoder_config)
        self.feature_view=feature_view;self.input_size=input_size
        self.register_buffer('feature_mean',torch.zeros(feature_dimension));self.register_buffer('feature_scale',torch.tensor(1.))
        self.head=OrderedHead(feature_dimension) if head_kind=='ordinal' else nn.Linear(feature_dimension,3)

    @torch.inference_mode()
    def predict_image(self,image,box,padding=.05,cache=None):
        device=next(self.parameters()).device;x,y,xx,yy=box;px,py=(xx-x)*padding,(yy-y)*padding
        patch=image.crop((max(0,int(x-px)),max(0,int(y-py)),min(image.width,int(xx+px)),min(image.height,int(yy+py))))
        roi=image_transform(self.input_size)(patch).unsqueeze(0).to(device);r=pooled_patch_features(self.encoder,roi)
        if self.feature_view=='dual':
            key=('dino_whole_features',id(self.encoder),self.input_size);whole=cache.get(key) if cache is not None else None
            if whole is None:
                whole=pooled_patch_features(self.encoder,image_transform(self.input_size)(image).unsqueeze(0).to(device))
                if cache is not None:cache[key]=whole
            r=torch.cat([r,whole],1)
        return self.head((r-self.feature_mean)/self.feature_scale)[0]
