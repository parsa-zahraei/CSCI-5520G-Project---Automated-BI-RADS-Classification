"""Approved ROI profile: MATLAB operation order, logical resize approximation.

Adapted from BUS-BRA cls_busdataset.m (GPL-3.0; attribution in LICENSE/README).
No Torch dependency for deterministic preprocessing or its verification.
"""
import math
import numpy as np
from PIL import Image
from dataset import PROFILE

SIZE=224
MEAN=np.array([.485,.456,.406],dtype=np.float32)[:,None,None]
STD=np.array([.229,.224,.225],dtype=np.float32)[:,None,None]


def matlab_round(x):
    x=np.asarray(x)
    return np.sign(x)*np.floor(np.abs(x)+.5)


def stretch(gray):
    hist=np.bincount(gray.astype(np.uint8).ravel(),minlength=256)
    cdf=np.cumsum(hist)/hist.sum()
    d=int(np.searchsorted(cdf,.05))+1
    c=int(np.searchsorted(cdf,.95))+1
    if c==d: return gray.copy(),{'d':d,'c':c,'flat_contrast_fallback':True}
    adjusted=matlab_round(255*(gray.astype(np.float64)-d)/(c-d))
    return np.clip(adjusted,0,255).astype(np.uint8),{'d':d,'c':c,'flat_contrast_fallback':False}


def _cubic(x):
    a=np.abs(x)
    return ((1.5*a-2.5)*a*a+1)*(a<=1) + (((-.5*a+2.5)*a-4)*a+2)*((a>1)&(a<=2))


def _weights(n,m):
    scale=m/n
    width=4/min(scale,1)
    centers=(np.arange(m)+.5)/scale-.5
    left=np.floor(centers-width/2).astype(int)
    indices=left[:,None]+np.arange(math.ceil(width)+2)[None,:]
    distance=centers[:,None]-indices
    weights=_cubic(distance*min(scale,1))*min(scale,1)
    weights/=weights.sum(axis=1,keepdims=True)
    # Half-sample symmetric boundary extension, including edge pixels.
    reflected=indices%(2*n)
    indices=np.where(reflected<n,reflected,2*n-1-reflected)
    return weights,indices


def bicubic(array,size=SIZE):
    """Separable antialiased Keys cubic. MATLAB parity is NOT certified."""
    x=np.asarray(array,dtype=np.float64)
    wy,iy=_weights(x.shape[0],size)
    temp=np.einsum('mt,mtw->mw',wy,x[iy,:])
    wx,ix=_weights(x.shape[1],size)
    return np.einsum('mt,hmt->hm',wx,temp[:,ix])


def compose(gray,mask,mode):
    gray=np.asarray(gray,dtype=np.float32)
    if mode=='image': return np.stack([gray,gray,gray],axis=0)
    binary=np.asarray(mask,dtype=bool)
    return np.stack([gray,gray*binary,255*binary.astype(np.float32)],axis=0)


def normalize(gray,mask,mode):
    return (compose(gray,mask,mode)/255-MEAN)/STD


def preprocess(image, mask=None, mode='image', empty_policy='full', intermediates=False):
    with Image.open(image) as source:
        original=np.asarray(source.convert('L')).copy()
    meta={'profile':PROFILE,'source_width':original.shape[1],'source_height':original.shape[0],
          'empty_mask_fallback':False,'mask_resized_to_source':False}
    stages={'original':original}
    if mode=='image':
        if mask is not None: raise ValueError('Image-only preprocessing must not use a mask')
        resized=np.asarray(Image.fromarray(original).resize((SIZE,SIZE),Image.Resampling.BILINEAR)).copy()
        return resized,None,({**meta,'stages':stages} if intermediates else meta)
    if mode!='roi' or mask is None: raise ValueError('ROI mode requires an explicit mask')
    with Image.open(mask) as source:
        raw=np.asarray(source.convert('L'))
        if not set(np.unique(raw)).issubset({0,1,255}):
            raise ValueError('Expected binary 0/1 or 0/255 mask, not probabilities')
        binary=raw>0
        if binary.shape!=original.shape:
            # Only known full-image 256x256 EMGANet export geometry is accepted.
            if binary.shape!=(256,256):
                raise ValueError('Unknown mask geometry: provide an aligned original-sized mask or full-image 256x256 export')
            binary=np.asarray(Image.fromarray(binary).resize((original.shape[1],original.shape[0]),Image.Resampling.NEAREST),dtype=bool)
            meta['mask_resized_to_source']=True
    stages['original_mask']=binary
    y,x=np.nonzero(binary)
    if not len(y):
        if empty_policy=='error': raise ValueError('Empty mask')
        bounds=(0,0,original.shape[1],original.shape[0]);meta['empty_mask_fallback']=True
    else:
        bounds=(max(int(x.min())-10,0),max(int(y.min())-10,0),
                min(int(x.max())+11,original.shape[1]),min(int(y.max())+11,original.shape[0]))
    x0,y0,x1,y1=bounds
    crop=original[y0:y1,x0:x1]; bm=binary[y0:y1,x0:x1]
    adjusted,info=stretch(crop);meta.update(info);meta['crop_xyxy']=list(bounds)
    h,w=adjusted.shape;t=int(matlab_round(abs(h-w)/2))
    pad=((t,t),(0,0)) if h<w else ((0,0),(t,t))
    padded=np.pad(adjusted,pad,mode='wrap');pm=np.pad(bm,pad,mode='constant')
    resized=np.clip(matlab_round(bicubic(padded)),0,255).astype(np.uint8)
    mask224=bicubic(pm.astype(np.float64))>=.5
    meta.update({'crop_height':h,'crop_width':w,'pad_each_side':t,'padded_shape':list(padded.shape),
                 'mask_resize':'antialiased_bicubic_threshold_ge_0.5_approximation'})
    if intermediates:
        stages.update({'cropped':crop,'cropped_mask':bm,'contrast':adjusted,'padded':padded,
                       'padded_mask':pm,'resized':resized,'resized_mask':mask224})
        meta['stages']=stages
    return resized,mask224,meta


def augment(gray,mask,rng):
    """One sampled geometry; photometric changes on grayscale only, then rebuild G/B."""
    from torchvision.transforms import functional as F, InterpolationMode
    parameters={'scale':rng.uniform(.7,1.2),'angle':rng.uniform(-10,10),
        'tx':rng.randint(-15,15),'ty':rng.randint(-15,15),
        'hflip':rng.random()<.5,'vflip':rng.random()<.5,
        'brightness':rng.uniform(-.1,.1),'contrast':rng.uniform(.9,1.1)}
    x=gray.astype(np.float32)
    x=np.clip((x-x.mean())*parameters['contrast']+x.mean()+255*parameters['brightness'],0,255)
    # 8-bit rounding is deliberate, recorded in preprocessing settings.
    image=Image.fromarray(np.clip(matlab_round(x),0,255).astype(np.uint8))
    bm=Image.fromarray(mask.astype(np.uint8)*255) if mask is not None else None
    if parameters['hflip']:
        image=F.hflip(image)
        if bm is not None:bm=F.hflip(bm)
    if parameters['vflip']:
        image=F.vflip(image)
        if bm is not None:bm=F.vflip(bm)
    kwargs=dict(angle=parameters['angle'],translate=[parameters['tx'],parameters['ty']],
                scale=parameters['scale'],shear=[0.,0.],fill=0)
    image=F.affine(image,interpolation=InterpolationMode.BILINEAR,**kwargs)
    if bm is not None:bm=F.affine(bm,interpolation=InterpolationMode.NEAREST,**kwargs)
    return np.asarray(image).copy(),(np.asarray(bm)>0 if bm is not None else None),parameters
