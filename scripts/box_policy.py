"""Class-preserving representative-box selection. Scores and disease labels stay unchanged."""
import copy
import math


def area(box):return max(0.,box[2]-box[0])*max(0.,box[3]-box[1])


def rank_features(entries):
    top=max(entries,key=lambda d:d['confidence']);b=top['bbox'];ta=max(area(b),1.)
    extent=[min(d['bbox'][0] for d in entries),min(d['bbox'][1] for d in entries),
            max(d['bbox'][2] for d in entries),max(d['bbox'][3] for d in entries)]
    ew,eh=max(extent[2]-extent[0],1.),max(extent[3]-extent[1],1.)
    result=[]
    for d in entries:
        x,y,xx,yy=d['bbox'];w,h=max(xx-x,1.),max(yy-y,1.)
        cx,cy=((x+xx)/2-extent[0])/ew,((y+yy)/2-extent[1])/eh
        result.append([math.log(max(d['confidence'],1e-6)),d['confidence']/top['confidence'],
                       math.log(w*h/ta),math.log(w/h),cx,cy,(cx-.5)**2+(cy-.5)**2,
                       w/ew,h/eh,w*h/(ew*eh)])
    return result


def forest_features(entries):
    """Geometry and cross-query agreement only; no labels, filenames or true stage."""
    base=rank_features(entries);weights=[d['confidence'] for d in entries];total=sum(weights)
    features=[]
    for index,d in enumerate(entries):
        x,y,xx,yy=d['bbox'];overlaps=[]
        for other in entries:
            a,b,aa,bb=other['bbox'];intersection=max(0,min(xx,aa)-max(x,a))*max(0,min(yy,bb)-max(y,b))
            union=area(d['bbox'])+area(other['bbox'])-intersection
            overlaps.append(intersection/max(union,1e-6))
        others=[v for i,v in enumerate(overlaps) if i!=index]
        features.append(base[index]+[d['confidence'],math.log1p(len(entries)),
            max(others,default=1.),sum(overlaps)/len(overlaps),sum(v*w for v,w in zip(overlaps,weights))/max(total,1e-6)])
    return features


def forest_scores(entries,trees):
    result=[]
    for features in forest_features(entries):
        predictions=[]
        for tree in trees:
            node=0
            while tree['left'][node]>=0:
                node=tree['left'][node] if features[tree['feature'][node]]<=tree['threshold'][node] else tree['right'][node]
            predictions.append(tree['value'][node])
        result.append(sum(predictions)/max(len(predictions),1))
    return result


def choose_box(entries,policy):
    entries=sorted(entries,key=lambda d:-d['confidence']);top=entries[0]
    mode=policy.get('mode','baseline');ratio=policy.get('ratio',.9)
    pool=[d for d in entries if d['confidence']>=top['confidence']*ratio]
    if mode=='learned_rank':
        features=rank_features(pool)
        scores=[sum((v-m)/max(s,1e-6)*w for v,m,s,w in zip(f,policy['mean'],policy['scale'],policy['weights'])) for f in features]
        return pool[max(range(len(pool)),key=lambda i:scores[i])]
    if mode=='forest_rank':
        scores=forest_scores(pool,policy['trees'])
        return pool[max(range(len(pool)),key=lambda i:scores[i])]
    if mode=='stage_agreement':
        return max(pool,key=lambda d:math.log(max(d['confidence'],1e-8))+
                   policy.get('alpha',.5)*math.log(max(d.get('stage_agreement',1.),1e-8)))
    if mode=='largest':return max(pool,key=lambda d:area(d['bbox']))
    if mode=='smallest':return min(pool,key=lambda d:area(d['bbox']))
    if mode=='median':return sorted(pool,key=lambda d:area(d['bbox']))[len(pool)//2]
    if mode=='central':
        # Coordinates are normalized by the enclosing extent, so this uses no labels or image ID.
        extent=[min(d['bbox'][0] for d in pool),min(d['bbox'][1] for d in pool),
                max(d['bbox'][2] for d in pool),max(d['bbox'][3] for d in pool)]
        cx,cy=(extent[0]+extent[2])/2,(extent[1]+extent[3])/2
        return min(pool,key=lambda d:((d['bbox'][0]+d['bbox'][2])/2-cx)**2+((d['bbox'][1]+d['bbox'][3])/2-cy)**2)
    return top


def apply_box_policy(entries,policies):
    out=copy.deepcopy(entries)
    for name,policy in policies.items():
        group=[d for d in out if d['class']==name]
        if not group or policy.get('mode','baseline')=='baseline':continue
        top=max(group,key=lambda d:d['confidence']);chosen=choose_box(group,policy)
        if chosen is top:continue
        original=list(top['bbox']);source_confidence=chosen['confidence']
        top['bbox']=list(chosen['bbox']);chosen['bbox']=original
        # The detector score is a class score. Keep the selected ROI's own score
        # separately so a refined representative box is never mistaken for a raw query.
        top['bbox_source_confidence']=source_confidence
        top['bbox_selection']=policy['mode']
    return out
