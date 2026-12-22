"""Display-domain checks on the shared, aligned reference area at 960 px."""
import cv2
import numpy as np


def delta_e00(left,right):
    """CIEDE2000 with kL=kC=kH=1, input arrays in CIELAB units."""
    l1,a1,b1 = np.moveaxis(np.asarray(left,dtype=np.float64),-1,0)
    l2,a2,b2 = np.moveaxis(np.asarray(right,dtype=np.float64),-1,0)
    def weight(c):
        power = (c/25)**7
        return np.sqrt(power/(1+power))
    factor = 1.5-.5*weight((np.hypot(a1,b1)+np.hypot(a2,b2))/2)
    x1,x2 = factor*a1,factor*a2
    c1,c2 = np.hypot(x1,b1),np.hypot(x2,b2)
    h1,h2 = (np.degrees(np.arctan2(b,x))%360 for b,x in ((b1,x1),(b2,x2)))
    neutral = (c1*c2)==0
    diff = h2-h1
    wrap = np.abs(diff)>180
    dh = np.where(neutral,0,np.where(wrap,diff-360*np.sign(diff),diff))
    h = np.where(neutral,h1+h2,((h1+h2)/2+180*wrap)%360)
    c = (c1+c2)/2
    y = ((l1+l2)/2-50)**2
    def cos(degrees):
        return np.cos(np.radians(degrees))
    t = 1-.17*cos(h-30)+.24*cos(2*h)+.32*cos(3*h+6)-.20*cos(4*h-63)
    dl = (l2-l1)/(1+.015*y/np.sqrt(20+y))
    dc = (c2-c1)/(1+.045*c)
    hue = 2*np.sqrt(c1*c2)*np.sin(np.radians(dh/2))/(1+.015*c*t)
    cross = -2*weight(c)*np.sin(np.radians(60*np.exp(-((h-275)/25)**2)))
    return np.sqrt(np.maximum(0,dl*dl+dc*dc+hue*hue+cross*dc*hue))


def small(bgr):
    h,w = bgr.shape[:2]
    img = cv2.resize(bgr,(960,max(1,round(h*960/w))),interpolation=cv2.INTER_AREA)
    return cv2.convertScaleAbs(img,alpha=1/257) if img.dtype==np.uint16 else img


def _lab(img,mask):
    values = cv2.cvtColor(img,cv2.COLOR_BGR2Lab)[mask].astype("f")
    values[:,0] *= 100/255
    values[:,1:] -= 128
    return values


def assess(image,base,target):
    h,w = target.shape[:2]
    if base.shape!=image.shape:
        raise ValueError("母版与基线画幅不一致")
    gray = lambda x: cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype("f")/255
    fixed,moving = gray(target),gray(image)
    M = np.eye(2,3,dtype="f")
    M[1,2] = (len(image)-h)/2
    best = 0.
    for mode in (cv2.MOTION_EUCLIDEAN,cv2.MOTION_AFFINE):
        try:
            score,trial = cv2.findTransformECC(fixed,moving,M.copy(),mode,(3,300,1e-7),None,5)
        except cv2.error:
            continue
        if score>best and np.isfinite(trial).all() and .65<np.linalg.det(trial[:,:2])<1.5:
            M,best = trial,float(score)
    def warp(x):
        return cv2.warpAffine(x,M,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    valid = cv2.warpAffine(np.ones(moving.shape,np.uint8),M,(w,h),
                           flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    mask = cv2.erode(valid,np.ones((9,9),np.uint8))>0
    if best<.55 or mask.mean()<.60:
        raise ValueError("母版与参考图有效重叠不足")
    graded = warp(image)
    ref,actual = _lab(target,mask),_lab(graded,mask)
    median,p90 = np.percentile(delta_e00(actual,ref),[50,90]).tolist()
    baseline = float(np.median(delta_e00(_lab(warp(base),mask),ref)))
    blurred = lambda img:_lab(cv2.GaussianBlur(img,(0,0),2),mask)
    p90s = float(np.percentile(delta_e00(blurred(graded),blurred(target)),90))
    diff = np.zeros((h,w),np.float32)
    diff[mask] = actual[:,2]-ref[:,2]
    blocks = []
    for i,j in np.ndindex(3,3):
        area = np.s_[h*i//3:h*(i+1)//3,w*j//3:w*(j+1)//3]
        keep = mask[area]
        if keep.mean()>=.60:
            blocks.append(float(diff[area][keep].mean()))
    if not blocks or ref[:,0].std()<1e-5:
        raise ValueError("参考区亮度或色差样本不足")
    b = max(blocks,key=abs)
    ratio = float(actual[:,0].std()/ref[:,0].std())
    black = float(np.percentile(actual[:,0],1)-np.percentile(ref[:,0],1))*2.55
    checks = dict(median=median<=baseline*.5 or (median<=3.5 and median<baseline),
                  smooth_p90=p90s<=16,bias_b=abs(b)<=2.5,contrast=ratio>=.93,black=black<=5+1e-5)
    return dict(delta_e00_median=median,delta_e00_p90=p90,baseline_median=baseline,
                delta_e00_p90_s2=p90s,b_max_dev=b,Lstd_ratio=ratio,p1_delta=black,
                overlap_px=int(mask.sum()),ecc=best,checks=checks,
                judgement="pass" if all(checks.values()) else "fail")


class Audit:
    def __init__(self,a):
        self.a = a
        self.base = {}
        self.output = {}

    def before(self,i,bgr):
        if i in self.a.ref_targets:
            self.base[i] = small(bgr)

    def after(self,i,bgr):
        if i in self.base:
            self.output[i] = small(bgr)

    def finish(self,master):
        audit = self.a.reference_info
        audit.update(criterion="median<=50% baseline or (median<=3.5 and improved), P90_s2<=16, |b|<=2.5, Lstd>=0.93, p1_delta<=5",
                     baseline="same frame after base grade, before reference and temporal lock",
                     aggregation="worst comparable anchor",width=960)
        decoded = set()
        if master and master.is_file() and self.output:
            cap = None
            try:
                cap = cv2.VideoCapture(str(master))
                for i in range(max(self.output)+1):
                    if not cap.grab():
                        break
                    if i in self.output:
                        ok,img = cap.retrieve()
                        if ok:
                            self.output[i] = small(img)
                            decoded.add(i)
            except cv2.error:
                pass
            finally:
                if cap is not None:
                    cap.release()
        for item in audit["frames"]:
            i = item["frame"]
            if item["style_only"]:
                item.update(judgement="not_comparable",reason="非同机位风格目标")
                continue
            item["measurement"] = "decoded_master" if i in decoded else "before_encode"
            try:
                item.update(assess(self.output[i],self.base[i],self.a.ref_targets[i]))
                if item["measurement"]!="decoded_master":
                    item["sample_judgement"] = item["judgement"]
                    item["judgement"] = "unavailable"
            except (cv2.error,ValueError,KeyError) as exc:
                reason = str(exc) if isinstance(exc,ValueError) else "参考帧解码或对齐失败"
                item.update(judgement="unavailable",reason=reason)
        measured = [f for f in audit["frames"] if "delta_e00_median" in f]
        for key in ("delta_e00_median","delta_e00_p90"):
            audit[key] = max((f[key] for f in measured),default=None)
        audit["judgement"] = ("fail" if any(f["judgement"]=="fail" for f in measured)
                              else "unavailable" if len(measured)!=len(audit["frames"]) or audit["unresolved"]
                              or any(f["judgement"]=="unavailable" for f in measured)
                              else "pass")
