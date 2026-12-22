"""Reference-calibrated, bounded local luminance contrast."""
import cv2
import numpy as np

def bands(gray):
    a=cv2.GaussianBlur(gray,(0,0),1.2)
    b=cv2.GaussianBlur(gray,(0,0),5.)
    c=cv2.GaussianBlur(gray,(0,0),15.)
    return np.stack((a-b,b-c),axis=-1)

def fit_detail(pred,target):
    zero=np.zeros(2,dtype="f")
    gray=lambda a: cv2.cvtColor(np.ascontiguousarray(a,dtype="f"),cv2.COLOR_BGR2GRAY)
    p,t=gray(pred),gray(target)
    if min(p.shape)<64:
        return zero,dict(status="small_sample")
    M=np.eye(2,3,dtype="f")
    try:
        cc,M=cv2.findTransformECC(p,t,M,cv2.MOTION_AFFINE,(3,80,1e-5),None,5)
    except cv2.error:
        return zero,dict(status="alignment_failed")
    h,w=p.shape
    corners=np.float32([[0,0],[w,0],[0,h],[w,h]])
    if cc<.85 or np.max(np.abs(corners@M[:,:2].T+M[:,2]-corners))>min(w,h)*.025:
        return zero,dict(status="alignment_uncertain",ecc=float(cc))
    flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP
    t=cv2.warpAffine(t,M,(w,h),flags=flags)
    valid=cv2.warpAffine(np.ones((h,w),np.uint8),M,(w,h),
                         flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    valid=cv2.erode(valid,np.ones((9,9),np.uint8))>0
    yy,xx=np.indices((h,w))
    valid &= (p>.025)&(p<.97)&(t>.025)&(t<.97)
    hold=valid&(((xx//24)+3*(yy//24))%7==0)
    train=valid&~hold
    if hold.sum()<256 or train.sum()<1024:
        return zero,dict(status="small_sample")
    B=bands(p)
    X=B[train].astype("float64")
    y=(t-p)[train].astype("float64")
    # Robust ridge regression limits misaligned edges and moving traffic.
    weights=np.ones(len(y))
    gain=np.zeros(2)
    for _ in range(3):
        gain=np.linalg.solve(X.T@(X*weights[:,None])+np.eye(2)*.002,X.T@(y*weights))
        gain=np.clip(gain,0,.75)
        residual=y-X@gain
        weights=np.minimum(1,.025/np.maximum(1e-6,np.abs(residual)))
    base=(t-p)[hold]
    change=np.clip(B[hold]@gain,-.035,.035)
    before=float(np.mean(np.abs(base)))
    after=float(np.mean(np.abs(base-change)))
    if after>=before*.98 or np.quantile(np.abs(base-change),.9)>np.quantile(np.abs(base),.9):
        gain[:]=0
    return gain.astype("f"),dict(status="accepted" if gain.any() else "unchanged",
                                 ecc=float(cc),gain=gain.tolist(),mae_before=before,mae_after=after)

def apply_detail(image,gain):
    if not np.any(gain):
        return image
    h,w=image.shape[:2]
    sw=min(480,w)
    small=cv2.resize(image,(sw,max(1,round(h*sw/w))),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small.astype("f")/65535,cv2.COLOR_BGR2GRAY)
    delta=np.clip(bands(gray)@gain,-.035,.035)*65535
    delta=cv2.resize(delta,(w,h),interpolation=cv2.INTER_LINEAR)
    # Equal RGB offsets preserve channel differences; limit at gamut boundaries.
    for y in range(0,h,64):
        block=image[y:y+64]
        d=delta[y:y+64]
        d=np.maximum(-block.min(axis=2).astype("f"),
                     np.minimum(65535-block.max(axis=2).astype("f"),d))
        block[:]=np.rint(block.astype("f")+d[:,:,None]).astype("uint16")
    return image
