"""Explicit, local SDR highlight compression. Never reconstruct clipped pixels."""
import argparse
import csv
import json
import math
import subprocess
import tempfile
import time
from contextlib import contextmanager, ExitStack
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import runlog, scene_grade
else:
    import runlog, scene_grade


def region(text):
    try:
        box = tuple(float(v) for v in text.split(","))
        if len(box)!=4 or not all(map(math.isfinite,box)) or min(box[:2])<0 or min(box[2:])<=0:
            raise ValueError
        return box
    except ValueError as exc:
        raise argparse.ArgumentTypeError("区域需要 x,y,w,h 正宽高") from exc


def bounds(box,W,H):
    x,y,w,h = box
    if max(box)<=1:
        x,y,w,h = x*W,y*H,w*W,h*H
    elif any(v!=int(v) for v in box):
        raise ValueError("像素区域需要四个整数，归一化区域需要全部在 0–1")
    if x+w>W+.0001 or y+h>H+.0001 or min(w,h)<3:
        raise ValueError("过曝区域超出输出画面或过小")
    return round(x),round(y),round(x+w)-round(x),round(y+h)-round(y)


def _byte(img):
    if img.dtype==np.uint16:
        return cv2.convertScaleAbs(img,alpha=1/257)
    return img


def detect_source(img,prev=None):
    H,W = img.shape[:2]
    # 960 wide at UHD, retain enough samples at smaller sizes.
    width = min(960,W)
    height = max(1,round(H*width/W))
    proxy = _byte(cv2.resize(img,(width,height),interpolation=cv2.INTER_AREA))
    lab = cv2.cvtColor(proxy,cv2.COLOR_BGR2Lab)
    y0 = int(height*.70)
    L = lab[...,0]
    threshold = max(115.,np.percentile(L[y0:],99.6)*.7)
    cand = np.uint8((L>threshold)&(lab[...,2]>138))
    cand[:y0] = 0
    k = max(1,round(width/240))*2+1
    cand = cv2.morphologyEx(cand,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    cand[:y0] = 0
    stats = cv2.connectedComponentsWithStats(cand)[2].reshape(-1,5)
    best,highest = None,0.
    for x,y,w,h,area in stats[1:]:
        if area<max(12,250*(width/960)**2) or h<max(3,12*width/960) or not 1.2<=w/h<=7.5:
            continue
        box = (x*W/width,y*H/height,w*W/width,h*H/height)
        distance = 0.
        if prev is not None:
            distance = math.hypot(box[0]+box[2]/2-prev[0],box[1]+box[3]/2-prev[1])/W
            if distance>.08:
                continue
        score = area/(1+distance*24)
        if score>highest:
            best,highest = box,score
    return best


def reference_data(path):
    bgr,_ = scene_grade.read_reference(path)
    H,W = bgr.shape[:2]
    if W>1280:
        bgr = cv2.resize(bgr,(1280,round(H*1280/W)),interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(bgr,cv2.COLOR_BGR2Lab)
    L = lab[...,0]
    mask = np.uint8((L>np.percentile(L,85))&(lab[...,2]>138))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    for i in sorted(range(1,len(stats)),key=lambda i:-int(stats[i,4])):
        x,y,w,h,area = stats[i]
        if area<50 or not .8<=w/h<=8:
            continue
        sel = labels[y:y+h,x:x+w]==i
        values = lab[y:y+h,x:x+w]
        median = np.median(values[sel],axis=0)
        if median[2]<145:
            continue
        sigma = max(w,h)*.05
        weights = sel.astype("f")
        def blur(a):
            return cv2.GaussianBlur(a,(0,0),sigma)
        shade = blur(weights*values[...,0])/np.maximum(blur(weights),1e-5)
        shade = np.clip((shade-shade[sel].mean())/30,-1.2,1.2)
        return median.tolist(),np.where(sel,shade,0).astype("f")
    raise ValueError("参考图没有可靠暖色发光面，请更换参考图或省略 --reference")


def core_luma(img,box):
    x,y,w,h = box
    cx,cy = x+w*.5,y+h*.58
    a,b = max(1,w*.16),max(1,h*.16)
    part = img[max(0,round(cy-b)):round(cy+b),max(0,round(cx-a)):round(cx+a)]
    if not part.size:
        raise ValueError("发光区核心为空")
    return float(np.percentile(cv2.cvtColor(_byte(part),cv2.COLOR_BGR2Lab)[...,0],60))


def _ellipse_mask(patch_shape, box, x0, y0, cy, rx, ry, sigma):
    """Float feather footprint. Pure geometry, shared by every quantisation path."""
    _h, _w = patch_shape[:2]
    x, y, w, h = box
    small = np.zeros((math.ceil(_h/4), math.ceil(_w/4)), np.float32)
    cv2.ellipse(small, (round((x-x0+.5*w)/4), round((y-y0+cy*h)/4)),
                (max(1, round(rx*w/4)), max(1, round(ry*h/4))), 0, 0, 360, 1., -1)
    # Keep the feather attached to the box instead of leaking Gaussian tails
    # across the whole frame for small boxes, then compact the tiny tail.
    radius = min(max(w, h)*sigma, .45*min(w, h))
    small = cv2.GaussianBlur(small, (0, 0), max(.5, radius/4))
    mask = cv2.resize(small, (_w, _h), interpolation=cv2.INTER_LINEAR)
    return np.clip((mask-.005)/.995, 0, 1)


def compress(img,box,lc,scale,reference,options):
    # All corrections, including ground spill, go to zero at unity gain.
    if scale>=1-1e-6 or lc<=0:
        return img
    H,W = img.shape[:2]
    x,y,w,h = box
    pad = math.ceil(max(w,h)*.95)+4
    x0,y0 = max(0,x-pad),max(0,y-pad)
    x1,y1 = min(W,x+w+pad),min(H,y+h+pad)
    patch = img[y0:y1,x0:x1]
    maximum = np.iinfo(img.dtype).max
    lab = cv2.cvtColor(patch.astype("f")/maximum,cv2.COLOR_BGR2Lab)
    L = lab[...,0]
    def ellipse(cy,rx,ry,sigma):
        return _ellipse_mask(patch.shape, box, x0, y0, cy, rx, ry, sigma)
    u = np.clip((L*2.55-.55*lc)/(.45*lc),0,1)
    # Spread the footprint far enough that an 8-bit ramp cannot jump by two
    # codes per pixel at the manual-box boundary. The core remains at scale.
    weight = u*u*(3-2*u)*np.minimum(1.4*ellipse(.56,.62,.78,.16),1.)
    amount = min(1.,(1-scale)/.14)
    L *= np.power(scale,weight)
    if reference is not None:
        median,shade = reference
        cw = (weight**1.2)*options.chroma*amount
        for channel in (1,2):
            lab[...,channel] += cw*(median[channel]-128-lab[...,channel])
        if options.texture:
            local = cv2.resize(shade,(w,h),interpolation=cv2.INTER_LINEAR)
            region = np.s_[y-y0:y-y0+h,x-x0:x-x0+w]
            # Feather the reference footprint so it cannot stamp a rectangle.
            shape = np.zeros_like(L)
            shape[region] = local
            shape = cv2.GaussianBlur(shape,(0,0),max(1.,max(w,h)*.015))
            L *= 1+shape*weight*options.texture*amount
    spill = options.ground*amount*ellipse(.95,.85,.55,.09) if options.ground else 0.
    adjusted = cv2.cvtColor(lab,cv2.COLOR_Lab2BGR)
    if options.ground:
        adjusted *= 1-spill[...,None]
    changed = (weight>1e-4)|(spill>1e-4)
    out = img.copy()
    out[y0:y1,x0:x1][changed] = np.rint(np.clip(adjusted[changed],0,1)*maximum).astype(img.dtype)
    return out


class Processor:
    def __init__(self,options):
        self.options = options
        self.ref = reference_data(options.reference) if options.reference else None
        self.rows = []
        self.box = self.scale = None
        self.misses = 0
        self.start = time.monotonic()
        self.progress = []

    def frame(self,img):
        H,W = img.shape[:2]
        self.size = [W,H]
        a = self.options
        prev = None if self.box is None else (self.box[0]+self.box[2]/2,self.box[1]+self.box[3]/2)
        detected = bounds(a.deblow_region,W,H) if a.deblow_region else detect_source(img,prev)
        if detected is not None:
            self.misses = 0
            self.box = detected if prev is None else tuple(.75*p+.25*q for p,q in zip(self.box,detected))
        else:
            self.misses += 1
            if self.misses>4:
                self.box = self.scale = None
        if self.box is None:
            self.rows.append([len(self.rows),0,0,0,0,None,1.,0,None,None,None,None])
            return img
        x,y,w,h = (int(round(v)) for v in self.box)
        w,h = min(W-x,w),min(H-y,h)
        box = (x,y,w,h)
        lc = core_luma(img,box)
        # Explicit numeric strengths are retained light fractions. Never brighten
        # the source or push an already corrected core below the target.
        target = 1. if lc<=a.target_l+2 else max(.4,a.target_l/lc)
        if a.strength!="auto":
            target = max(target,float(a.strength)) if a.strength else 1.
        if self.scale is None:
            self.scale = target
        else:
            self.scale += float(np.clip(.15*(target-self.scale),-.019,.019))
        if self.scale>.9999:
            self.scale = 1.
        out = compress(img,box,lc,self.scale,self.ref,a)
        def clip(frame):
            patch = frame[y:y+h,x:x+w]
            return float(np.mean(patch.min(axis=2)>=250*(257 if frame.dtype==np.uint16 else 1))*100)
        self.rows.append([len(self.rows),*box,lc,self.scale,int(detected is not None),
                          clip(img),clip(out),core_luma(out,box),
                          float(np.median(cv2.cvtColor(_byte(out[y:y+h,x:x+w]),cv2.COLOR_BGR2Lab)[...,0]))])
        return out

    def update(self,total):
        count = len(self.rows)
        if count%30 and count!=total:
            return
        elapsed = time.monotonic()-self.start
        eta = round(elapsed*max(0,total-count)/count,1) if total else None
        item = dict(frame=count,total=total,elapsed_s=round(elapsed,2),eta_s=eta)
        self.progress.append(item)
        runlog.event("progress",stage="deblow",**item)
        if total:
            print(f"局部高光 {count}/{total}，预计剩余 {eta:.0f} 秒",flush=True)

    def report(self,directory,source,dst,fps):
        rows = self.rows
        if not rows:
            raise ValueError("视频没有可处理帧")
        hits = [r for r in rows if r[7]]
        missed = [r[0] for r in rows if not r[7]]
        centers = np.array([[r[1]+r[3]/2,r[2]+r[4]/2] for r in rows if r[3]])
        scales = [r[6] for r in rows]
        delta = np.abs(np.diff(scales)) if len(rows)>1 else np.array([0.])
        a = self.options
        report = dict(mode="deblow",input=source.name,output=dst.name if dst else None,
            frames=len(rows),fps=float(fps),size=self.size,
            detect=dict(failed_frames=len(missed),failed_frames_detail=missed,
                        bbox_center_x_range=[float(centers[:,0].min()),float(centers[:,0].max())] if hits else None,
                        max_jump_px=float(np.linalg.norm(np.diff(centers,axis=0),axis=1).max()) if len(centers)>1 else 0.),
            scale=dict(min=min(scales),max=max(scales),frame_delta_median=float(np.median(delta)),
                       frame_delta_max=float(delta.max())),
            params=dict(target_l=a.target_l,ground=a.ground,chroma=a.chroma,texture=a.texture,
                        strength=a.strength,region=a.deblow_region),
            reference=dict(path=a.reference.name,lab_median=self.ref[0]) if self.ref else None,
            clip_before_pct=float(np.mean([r[8] for r in hits])) if hits else None,
            clip_after_pct=float(np.mean([r[9] for r in hits])) if hits else None,
            elapsed_s=round(time.monotonic()-self.start,2))
        report["progress"] = self.progress
        report["audio"] = getattr(self,"audio","sequence")
        report["detect"]["failure_rate"] = len(missed)/len(rows)
        report["target_l_median"] = float(np.median([r[11] for r in hits])) if hits else None
        report["core_l60_median"] = float(np.median([r[10] for r in hits])) if hits else None
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/"deblow_frames.csv").open("x",encoding="utf8",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame","x","y","w","h","core_L","scale","det","clip_before","clip_after","output_core_L","region_L_median"])
            writer.writerows(rows)
        with (directory/"deblow_report.json").open("x",encoding="utf8") as f:
            json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        runlog.event("result",frames=len(rows),missed=len(missed))
        if not hits:
            raise ValueError("整段没有定位到发光区域，请指定 --deblow-region")
        return report


@contextmanager
def encoder(ff,path,w,h,rate,crf,audio=None):
    cmd = [ff,"-nostdin","-n","-v","error","-f","rawvideo","-pix_fmt","bgr24",
           "-s",f"{w}x{h}","-r",str(rate),"-i","-"]
    if audio is not None:
        cmd += ["-i",str(audio),"-map","0:v:0","-map","1:a?","-c:a","copy"]
    cmd += ["-vf","scale=in_range=full:out_range=tv:out_color_matrix=bt709",
            "-c:v","libx264","-crf",str(crf),"-pix_fmt","yuv420p","-colorspace","bt709",
            "-movflags","+faststart",str(path)]
    proc = subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        yield proc.stdin
        proc.stdin.close()
        code = proc.wait()
        if code:
            raise RuntimeError(f"高光处理编码失败，退出码 {code}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if not proc.stdin.closed:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass


def side_by_side(left,right):
    h,w = left.shape[:2]
    scale = min(960/w,1080/h)
    size = (max(1,round(w*scale)),max(1,round(h*scale)))
    canvas = np.zeros((1080,1920,3),np.uint8)
    y = (1080-size[1])//2
    for i,img in enumerate((left,right)):
        x = i*960+(960-size[0])//2
        canvas[y:y+size[1],x:x+size[0]] = _byte(cv2.resize(img,size,interpolation=cv2.INTER_AREA))
    return canvas


def validate(a):
    if a.strength!="auto":
        presets = {"light":.85,"medium":.72,"strong":.60}
        a.strength = float(presets.get(a.strength,a.strength))
        if not 0<=a.strength<=1:
            raise ValueError("--strength 应为 auto 或 0 到 1")
    if not (1<=a.target_l<=255 and 0<=a.chroma<=1 and 0<=a.texture<=.08 and 0<=a.ground<=1):
        raise ValueError("检查目标亮度 1–255、色度和地面 0–1、纹理 0–0.08")
    if a.reference and not a.reference.is_file():
        raise ValueError("高光参考图不可用")


def new_path(path):
    if path.exists() or path.is_symlink():
        raise ValueError(f"高光处理不覆盖已有文件，请更换输出位置 {path.name}")


def publish(tmp,path):
    new_path(path)
    # Exclusive creation of the final name, even when concurrent jobs race.
    import os
    if os.name=="nt":
        # Windows rename is exclusive and also works on volumes without hard links.
        os.rename(tmp,path)
    else:
        os.link(tmp,path)


class Session:
    """One processor per clip. Side comparison is separate from stabilization QC."""
    def __init__(self,a,ff):
        validate(a)
        self.a,self.ff = a,ff
        self.video = a.cmd=="deblow"
        self.directory = (a.report or (a.out.parent/(a.out.stem+"_report") if self.video else a.out)).resolve()
        if not self.video:
            root = a.source.resolve()
            if self.directory==root or root in self.directory.parents:
                raise ValueError("高光报告不能写入原始序列")
            if a.out.exists() and any(a.out.iterdir()):
                raise ValueError("高光修复请指定全新输出目录")
        self.side = self.directory/"deblow_compare_1080p.mp4"
        for name in ("deblow_report.json","deblow_frames.csv","deblow_compare_1080p.mp4"):
            new_path(self.directory/name)
        self.processor = Processor(a)
        self.stack = ExitStack()
        self.writer = None
        self.active_encoders = []

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        try:
            return self.stack.__exit__(*exc)
        finally:
            for proc in self.active_encoders:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

    def apply(self,img,rate,total=0):
        result = self.processor.frame(img)
        self.processor.update(total)
        if not getattr(self.a,"no_compare",False):
            if self.writer is None:
                self.directory.mkdir(parents=True,exist_ok=True)
                tmp = self.stack.enter_context(tempfile.TemporaryDirectory(dir=self.directory))
                self.tmp_side = Path(tmp)/"side.mp4"
                self.encoder_stack = self.stack.enter_context(ExitStack())
                self.writer = self.encoder_stack.enter_context(encoder(self.ff,self.tmp_side,1920,1080,rate,18))
            self.writer.write(side_by_side(img,result).tobytes())
        return result

    def finish(self,dst,fps):
        if self.writer is not None:
            self.encoder_stack.close()
        report = self.processor.report(self.directory,self.a.source,dst,fps)
        if self.writer is not None:
            publish(self.tmp_side,self.side)
        self.active_encoders.clear()
        return report


def audio_signatures(av,path):
    """Compare compressed audio packets without writing audio data to reports."""
    import hashlib
    with av.open(str(path)) as container:
        tracks = list(container.streams.audio)
        if not tracks:
            return []
        digests = {s.index:hashlib.sha256() for s in tracks}
        for packet in container.demux(*tracks):
            if packet.size:
                digests[packet.stream.index].update(bytes(packet))
        return [v.digest() for v in digests.values()]


def video(a,ff):
    # Use rational frame rates and check timestamps. VFR needs a timestamp-aware encoder.
    try:
        import av
    except ImportError as exc:
        raise ValueError("独立视频入口需要 PyAV（av），序列入口不需要") from exc
    src,dst = a.source.resolve(),a.out.absolute()
    if not src.is_file() or dst.suffix.lower()!=".mp4" or src==dst.resolve():
        raise ValueError("请指定可读取的视频与独立的 MP4 输出文件")
    if not dst.stem.lower().endswith("_deblow"):
        dst = dst.with_name(dst.stem+"_deblow.mp4")
    new_path(dst)
    a.out = dst
    dst.parent.mkdir(parents=True,exist_ok=True)
    with av.open(str(src)) as container, Session(a,ff) as job:
        stream = next((s for s in container.streams.video if s.width and s.height),None)
        if stream is None or not stream.average_rate or stream.average_rate<=0:
            raise ValueError("未找到有效视频或帧率")
        if getattr(stream.codec_context,"color_trc",None) in (16,18):
            raise ValueError("独立高光入口只支持 SDR，不能直接转换 PQ 或 HLG")
        W,H,rate = stream.width,stream.height,stream.average_rate
        if W%2 or H%2:
            raise ValueError("H.264 4:2:0 要求偶数宽高")
        runlog.event("input",width=W,height=H,fps=float(rate),frames=stream.frames)
        if a.deblow_region:
            bounds(a.deblow_region,W,H)
        with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
            tmp = Path(temp)/"main.mp4"
            with encoder(ff,tmp,W,H,rate,16,src) as pipe:
                first = None
                for i,frame in enumerate(container.decode(stream)):
                    if (frame.width,frame.height)!=(W,H) or frame.pts is None:
                        raise ValueError("视频尺寸变化或缺少时间戳")
                    stamp = frame.pts*frame.time_base
                    if first is None:
                        first = stamp
                    if abs(float((stamp-first)*rate)-i)>.25:
                        raise ValueError("检测到可变帧率或时间戳断点，已停止以防音画不同步")
                    bgr = frame.to_ndarray(format="bgr24")
                    pipe.write(job.apply(bgr,rate,stream.frames).tobytes())
            if stream.frames and stream.frames!=len(job.processor.rows):
                raise ValueError("解码帧数与源文件声明不一致")
            with av.open(str(tmp)) as output:
                track = output.streams.video[0]
                if (track.frames!=len(job.processor.rows) or track.average_rate!=rate or
                        len(output.streams.audio)!=len(container.streams.audio)):
                    raise ValueError("输出帧数、帧率或音轨数量复核失败")
            if container.streams.audio:
                if audio_signatures(av,src)!=audio_signatures(av,tmp):
                    raise ValueError("音频压缩数据与原片不一致，未发布")
                job.processor.audio = "packet_payload_verified"
            else:
                job.processor.audio = "no_audio"
            job.finish(dst,rate)
            publish(tmp,dst)
    print(f"高光处理完成 {dst}，报告 {job.directory}")
