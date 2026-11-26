"""Versioned severity checkpoint runtime, including legacy ResNet18 checkpoints."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms


def classifier(architecture, classes=3, pretrained=False):
    if architecture == 'resnet18':
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, classes)
    elif architecture == 'efficientnet_b0':
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, classes)
    elif architecture == 'convnext_tiny':
        net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, classes)
    else:
        raise ValueError(f'Unsupported severity architecture: {architecture}')
    return net


def feature_extractor(architecture, pretrained=False):
    net = classifier(architecture, 3, pretrained)
    if architecture == 'resnet18':
        size = net.fc.in_features
        net.fc = nn.Identity()
    else:
        size = net.classifier[-1].in_features
        net.classifier[-1] = nn.Identity()
    return net, size


class OrderedHead(nn.Module):
    """Three probabilities from a score and two strictly ordered thresholds."""
    def __init__(self, dimension):
        super().__init__()
        self.score = nn.Linear(dimension, 1)
        self.first = nn.Parameter(torch.tensor(-.5))
        self.gap = nn.Parameter(torch.tensor(0.))

    def forward(self, features):
        score = self.score(features)
        gap = F.softplus(self.gap).clamp_min(1e-6)
        a = score - self.first
        b = a - gap
        middle = F.logsigmoid(a) + F.logsigmoid(-b) + torch.log(-torch.expm1(-gap))
        return torch.cat([F.logsigmoid(-a), middle, F.logsigmoid(b)], 1)


class KernelHead(nn.Module):
    """Class-balanced kernel density on frozen embeddings; prototypes are training-only."""
    def __init__(self,dimension,count):
        super().__init__()
        self.register_buffer('prototypes',torch.zeros(count,dimension))
        self.register_buffer('labels',torch.zeros(count,dtype=torch.long))
        self.register_buffer('bandwidth',torch.tensor(16.))

    def forward(self,features):
        similarities=F.normalize(features,dim=1) @ F.normalize(self.prototypes,dim=1).T
        out=[]
        for c in range(3):
            selected=similarities[:,self.labels==c]
            if selected.shape[1]:out.append(torch.logsumexp(selected*self.bandwidth,dim=1)-torch.log(torch.tensor(float(selected.shape[1]),device=features.device)))
            else:out.append(torch.full((len(features),),-1e4,device=features.device))
        return torch.stack(out,1)


class FrozenFeatures(nn.Module):
    def __init__(self, architectures, head_kind='linear',prototype_count=0,extracted=None):
        super().__init__()
        extracted = extracted if extracted is not None else [feature_extractor(a) for a in architectures]
        self.backbones = nn.ModuleList([n for n, _ in extracted])
        dimension = sum(n for _, n in extracted)
        self.register_buffer('feature_mean', torch.zeros(dimension))
        self.register_buffer('feature_scale', torch.tensor(1.))
        if head_kind=='ordinal':self.head=OrderedHead(dimension)
        elif head_kind=='mlp':self.head=nn.Sequential(nn.Linear(dimension,128),nn.GELU(),nn.Dropout(.25),nn.Linear(128,3))
        elif head_kind=='kernel':self.head=KernelHead(dimension,prototype_count)
        else:self.head=nn.Linear(dimension,3)

    def forward(self, image):
        logits = []
        for view in (image, image.flip(-1)):
            features = torch.cat([F.normalize(n(view), dim=1) for n in self.backbones], 1)
            logits.append(self.head((features-self.feature_mean)/self.feature_scale))
        return torch.stack(logits).mean(0)


class FlipAverage(nn.Module):
    def __init__(self, net, enabled):
        super().__init__()
        self.net, self.enabled = net, enabled

    def forward(self, image):
        out = self.net(image)
        return (out + self.net(image.flip(-1))) / 2 if self.enabled else out


class ProbabilityEnsemble(nn.Module):
    def __init__(self, members, weights, temperatures, input_size):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.weights, self.temperatures = weights, temperatures
        self.input_size = input_size

    def forward(self, image):
        probabilities = []
        for member, weight, temperature in zip(self.members, self.weights, self.temperatures):
            x = image
            if member.input_size != self.input_size:
                x = F.interpolate(x, size=(member.input_size, member.input_size), mode='bilinear', align_corners=False, antialias=True)
            probabilities.append(weight * (member(x)/temperature).softmax(1))
        return torch.stack(probabilities).sum(0).clamp_min(1e-7).log()


class SpatialEnsemble(nn.Module):
    """Members can use an ROI or the whole photograph; never squeeze both into one tensor."""
    def __init__(self,members,weights,temperatures):
        super().__init__();self.members=nn.ModuleList(members)
        self.weights,self.temperatures=weights,temperatures


class SpatialLogitAdjustment(nn.Module):
    def __init__(self,member,temperature,bias):
        super().__init__();self.member=member
        if temperature<=0:raise ValueError('Severity adjustment temperature must be positive')
        self.register_buffer('adjustment_temperature',torch.tensor(float(temperature)))
        self.register_buffer('adjustment_bias',torch.as_tensor(bias,dtype=torch.float32))


class SpatialMultiCrop(nn.Module):
    def __init__(self,member,paddings,weights,temperature):
        super().__init__();self.member=member;self.paddings=paddings;self.weights=weights;self.temperature=temperature


def severity_decision(probabilities,metadata=None):
    rule=(metadata or {}).get('calibration',{}).get('decision_rule','argmax')
    if rule=='posterior_median':return int((probabilities.cumsum(0)[:-1]<.5).sum())
    if rule=='expected_round':return int(torch.floor((probabilities*torch.arange(len(probabilities),device=probabilities.device)).sum()+.5).clamp(0,len(probabilities)-1))
    return int(probabilities.argmax())


@torch.inference_mode()
def spatial_logits(model,image,box,padding=.05,cache=None):
    # This cache belongs to one diagnose() call, never to the persistent model.
    key=(id(model),'whole') if getattr(model,'input_view','roi')=='whole' else (id(model),tuple(box),padding)
    if cache is not None and key in cache:return cache[key]
    if isinstance(model,SpatialLogitAdjustment):
        result=spatial_logits(model.member,image,box,padding,cache)/model.adjustment_temperature+model.adjustment_bias
        if cache is not None:cache[key]=result
        return result
    if isinstance(model,SpatialMultiCrop):
        probabilities=[w*(spatial_logits(model.member,image,box,pad,cache)/model.temperature).softmax(0)
                       for pad,w in zip(model.paddings,model.weights) if w>0]
        result=torch.stack(probabilities).sum(0).clamp_min(1e-7).log()
        if cache is not None:cache[key]=result
        return result
    if getattr(model,'is_dual_view',False):
        result=model.predict_image(image,box,padding,cache)
        if cache is not None:cache[key]=result
        return result
    if isinstance(model,SpatialEnsemble):
        probs=[w*(spatial_logits(member,image,box,padding,cache)/t).softmax(0)
               for member,w,t in zip(model.members,model.weights,model.temperatures) if w>0]
        result=torch.stack(probs).sum(0).clamp_min(1e-7).log()
        if cache is not None:cache[key]=result
        return result
    if getattr(model,'input_view','roi')=='whole':patch=image
    else:
        x,y,xx,yy=box;px,py=(xx-x)*padding,(yy-y)*padding
        patch=image.crop((max(0,int(x-px)),max(0,int(y-py)),min(image.width,int(xx+px)),min(image.height,int(yy+py))))
    tensor=image_transform(model.input_size)(patch).unsqueeze(0)
    reference=next(model.parameters(),None)
    if reference is None:reference=next(model.buffers(),tensor)
    result=model(tensor.to(reference.device))[0]
    if cache is not None:cache[key]=result
    return result


@torch.inference_mode()
def add_stage_agreement(model,image,entries,cache=None):
    if not isinstance(model,SpatialEnsemble):return entries
    whole=(spatial_logits(model.members[0],image,entries[0]['bbox'],cache=cache)/model.temperatures[0]).softmax(0)
    for entry in entries:
        roi=(spatial_logits(model.members[1],image,entry['bbox'],cache=cache)/model.temperatures[1]).softmax(0)
        entry['stage_agreement']=float((whole*roi).sum())
    return entries


def _backbone_key(architecture,state):
    """Include buffers and tensor metadata, so equal architecture alone never shares weights."""
    digest=hashlib.sha256(architecture.encode())
    for name,value in sorted(state.items()):
        digest.update(repr((name,str(value.dtype),tuple(value.shape))).encode())
        raw=value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(raw))
    return architecture,digest.hexdigest()


def load_checkpoint(checkpoint,*,backbone_pool=None):
    """A caller-owned pool may share exact frozen backbones within one serving model set.

    Direct calls retain independent modules. Pools must not cross devices or
    independently trainable model instances.
    """
    architecture = checkpoint.get('architecture', 'resnet18')
    if architecture=='spatial_multicrop':
        model=SpatialMultiCrop(load_checkpoint(checkpoint['member'],backbone_pool=backbone_pool),
                               checkpoint['paddings'],checkpoint['member_weights'],checkpoint['member_temperature'])
    elif architecture == 'spatial_logit_adjustment':
        model=SpatialLogitAdjustment(load_checkpoint(checkpoint['member'],backbone_pool=backbone_pool),
                                     checkpoint['adjustment_temperature'],checkpoint['adjustment_bias'])
    elif architecture == 'dual_view_ordinal':
        from severity_dual_runtime import DualViewSeverity
        model=DualViewSeverity(checkpoint.get('backbone_architecture','convnext_tiny'),1,checkpoint.get('hidden',256),False,
                               checkpoint.get('roi_size',384),checkpoint.get('whole_size',224))
        model.load_state_dict(checkpoint['model_state']);model.head_mix=checkpoint.get('head_mix',1.);model.flip_tta=checkpoint.get('flip_tta',True)
    elif architecture == 'detector_feature_severity':
        from severity_dino_runtime import DinoSeverity
        state=checkpoint['model_state'];encoder=None;key=None
        if backbone_pool is not None:
            body={k[len('encoder.'):]:v for k,v in state.items() if k.startswith('encoder.')}
            key=_backbone_key('dino_stage:'+repr(sorted(checkpoint['encoder_config'].items())),body)
            if key in backbone_pool:encoder=backbone_pool[key][0]
        model=DinoSeverity(checkpoint['encoder_config'],checkpoint['feature_dimension'],checkpoint['head_kind'],
                           checkpoint['feature_view'],checkpoint.get('input_size',320),encoder)
        if encoder is None:
            model.load_state_dict(state)
            if backbone_pool is not None:backbone_pool[key]=(model.encoder,0)
        else:
            loaded=model.load_state_dict({k:v for k,v in state.items() if not k.startswith('encoder.')},strict=False)
            missing=[k for k in loaded.missing_keys if not k.startswith('encoder.')]
            if missing or loaded.unexpected_keys:raise RuntimeError('Invalid detector-feature severity checkpoint')
    elif architecture == 'spatial_ensemble':
        model=SpatialEnsemble([load_checkpoint(c,backbone_pool=backbone_pool) for c in checkpoint['members']],checkpoint['member_weights'],checkpoint['member_temperatures'])
    elif architecture == 'ensemble':
        model = ProbabilityEnsemble([load_checkpoint(c,backbone_pool=backbone_pool) for c in checkpoint['members']],
            checkpoint['member_weights'], checkpoint['member_temperatures'], checkpoint.get('input_size', 320))
    elif architecture == 'frozen_features':
        if backbone_pool is None:
            model = FrozenFeatures(checkpoint['feature_architectures'], checkpoint['head_kind'],checkpoint.get('prototype_count',0))
            model.load_state_dict(checkpoint['model_state'])
        else:
            extracted=[];state=checkpoint['model_state']
            for i,arch in enumerate(checkpoint['feature_architectures']):
                prefix=f'backbones.{i}.';body={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
                key=_backbone_key(arch,body)
                if key not in backbone_pool:
                    net,dimension=feature_extractor(arch);net.load_state_dict(body)
                    backbone_pool[key]=(net,dimension)
                extracted.append(backbone_pool[key])
            model=FrozenFeatures(checkpoint['feature_architectures'],checkpoint['head_kind'],checkpoint.get('prototype_count',0),extracted=extracted)
            head={k:v for k,v in state.items() if not k.startswith('backbones.')}
            loaded=model.load_state_dict(head,strict=False)
            missing=[k for k in loaded.missing_keys if not k.startswith('backbones.')]
            if missing or loaded.unexpected_keys:
                raise RuntimeError(f'Invalid severity checkpoint: missing={missing}, unexpected={loaded.unexpected_keys}')
    else:
        model = classifier(architecture, len(checkpoint['classes']))
        model.load_state_dict(checkpoint['model_state'])
        model = FlipAverage(model, checkpoint.get('flip_tta', False))
    model.input_size = checkpoint.get('input_size', 224)
    model.input_view = checkpoint.get('input_view','roi')
    model.severity_metadata = {k: checkpoint[k] for k in ('calibration', 'test_metrics') if k in checkpoint}
    return model.eval()


def image_transform(size):
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
