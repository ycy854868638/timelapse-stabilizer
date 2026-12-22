"""City-only light transitions and protection against smoothing real switch-ons."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter


def light_map(bgr):
    """Tile occupancy from the strongest channel, including saturated blue LEDs."""
    bgr = cv2.resize(bgr, (640,360), interpolation=cv2.INTER_AREA)
    peak = bgr.max(axis=2).astype('f')
    background = cv2.GaussianBlur(peak, (0,0), 6)
    # Soft thresholds avoid switching whole banks of windows at a single code value.
    emission = np.clip((peak-90)/75,0,1)*np.clip((peak-background-18)/45,0,1)
    tiles = cv2.resize(emission, (20,12), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return np.r_[tiles[3:].ravel(), np.median(gray[:155]), np.median(gray[205:])]



LABELS = {"dusk":"日转夜", "dawn":"夜转日", "switch_on":"集中亮灯",
          "night":"纯夜景", "day":"白天城市"}


def trend(track):
    k = max(1,len(track)//6)
    changes = np.median(track[-k:],axis=0)-np.median(track[:k],axis=0)
    return {key:float(changes[i]) for key,i in (("sky",2),("street",3),("lamps",9))}


def baseline(track):
    """Infer the ambient trend separately from the local lighting event."""
    changes = trend(track)
    sky,street,lamps = changes["sky"],changes["street"],changes["lamps"]
    # A camera ramp can keep the sky nearly constant around sunrise.
    if sky <= -24 or (sky <= -5 and street < -7 and lamps > .0015):
        return "dusk"
    if sky >= 24 or (sky >= 4 and street > 7 and lamps < -.0015):
        return "dawn"
    return "night" if np.median(track[:,2]) < 88 else "day"


def gradual(observations,moving):
    """Persistent local increases must outpace the surrounding ambient ramp."""
    n = len(observations)
    if n<32:
        return []
    light = median_filter(observations[:,:-2],size=(5,1),mode="nearest")
    ambient = observations[:,-2:]
    candidates = []
    for span in sorted({max(16,n//10),max(24,n//4)}):
        width = max(3,span//8)
        for left in range(0,n-span+1,max(1,width//2)):
            right = left+span
            # Eight robust time bins reduce noise from individual headlights.
            levels = np.stack([np.median(part,axis=0) for part in np.array_split(light[left:right],8)])
            delta = levels[-1]-levels[0]
            step = np.diff(levels,axis=0)
            on = ((delta>(.025 if moving else .012)) &
                  (step.min(0)>-.24*delta) &
                  (step.max(0)<.78*delta) &
                  ((step>.045*delta).sum(0)>=3) &
                  (levels[-2]>levels[0]+.55*delta))
            if on.sum()<(9 if moving else 4):
                continue
            strength = float(np.sort(delta[on])[-16:].sum())
            if strength < (.45 if moving else .13):
                continue
            change = np.median(ambient[right-width:right],0)-np.median(ambient[left:left+width],0)
            if min(change)>4 or (moving and np.maximum(-delta,0).sum()>.55*delta[on].sum()):
                continue
            # Uniform full-length ramps belong to ambient, not a switch event.
            signal = light[:,on].mean(1)
            before = signal[max(0,left-span):left]
            after = signal[right:right+span]
            gain = float(delta[on].mean())
            outside = []
            if len(before)>=width:
                outside.append((levels[0,on].mean()-np.median(before[:width]))*span/len(before))
            if len(after)>=width:
                outside.append((np.median(after[-width:])-levels[-1,on].mean())*span/len(after))
            if not outside or gain<=1.5*max(0,float(np.mean(outside))):
                continue
            if len(after)>=width and np.median(after[:width])<levels[0,on].mean()+.65*gain:
                continue
            growth = np.diff(levels[:,on].mean(1))
            active = np.flatnonzero(growth>.06*gain)
            if not len(active):
                continue
            start = left+int(active[0]*span/8)
            end = min(n-1,left+int((active[-1]+2)*span/8))
            peak = left+round((int(growth.argmax())+1)*span/8)
            candidates.append(dict(start=start,end=end,peak=peak,tiles=int(on.sum()),
                                   score=round(strength,5),type="gradual"))
    return sorted(candidates,key=lambda e:e["score"],reverse=True)


def detect(observations, moving=False):
    """Find sustained, spatially distributed increases over adjacent time windows."""
    n = len(observations)
    if n < 7:
        return []
    light = observations[:,:-2]
    ambient = observations[:,-2:]
    # Require evidence in multiple frames on both sides. Use a short window
    # for hard switches and a longer one for banks that light in succession.
    w = min(9,max(3,n//22))
    marks = []
    for i in range(w,n-w+1):
        pre = light[i-w:i]
        post = light[i:i+w]
        delta = np.median(post,0)-np.median(pre,0)
        # Count only tiles that stay on. A headlight traversing the image or
        # a single flash should not qualify.
        on = (delta > .055) & ((post > np.median(pre,0)+.035).mean(0) >= .65)
        if on.sum() < (6 if moving else 4):
            continue
        strongest = float(np.sort(delta[on])[-12:].sum())
        if strongest < (.86 if moving else .58) or delta.max() < .105:
            continue
        # A broad increase in both sky and road suggests exposure compensation.
        change = np.median(ambient[i:i+w],0) - np.median(ambient[i-w:i],0)
        if min(change) > 7 and abs(change[0]-change[1]) < max(change)*.75:
            continue
        # A switch is faster than an ordinary blue-hour ramp. Require most
        # of the change to occur within the short central part of the window.
        r = max(1,w//3)
        jump = np.mean(light[i:i+r],0)-np.mean(light[i-r:i],0)
        if jump[on].sum() < .56*delta[on].sum():
            continue
        if moving and np.maximum(-delta,0).sum() > np.maximum(delta,0).sum()*.72:
            continue
        marks.append((i, strongest, int(on.sum())))
    events = []
    for i, score, tiles in marks:
        if not events or i-events[-1]["end"] > w:
            events.append(dict(start=i, end=i, peak=i, tiles=tiles, score=round(score,4)))
        else:
            event = events[-1]
            event["end"] = i
            if score > event["score"]:
                event.update(peak=i, tiles=tiles, score=round(score,4))
    for ramp in gradual(observations,moving):
        if not any(ramp["start"]<=e["end"]+w and ramp["end"]>=e["start"]-w for e in events):
            events.append(ramp)
    return sorted(events,key=lambda e:e["peak"])


def describe(track, observations, ids, moving=False):
    ambient = baseline(track)
    events = detect(observations, moving)
    for event in events:
        for key in ("start","peak","end"):
            event[key] = int(ids[event[key]])
    kind = "switch_on" if events else ambient
    note = "" if events else "未检测到集中亮灯，按环境趋势处理"
    return dict(kind=kind, label=LABELS[kind], ambient=ambient, events=events,
                delta=trend(track),note=note,
                evaluated_frames=len(ids))


def protection(n, events, sigma=10, half=0):
    """Multipliers for correction/temporal mixing, with a flat protected core."""
    keep = np.ones(n, dtype='f')
    for event in events:
        # No averaging across the switch and no correction halo on either side.
        radius = max(half,2,int(np.ceil(sigma)))
        fade = max(3,int(np.ceil(1.5*sigma)))
        distance = np.maximum(event["start"]-1-np.arange(n),np.arange(n)-event["end"])
        u = np.clip((distance-radius)/fade,0,1)
        keep = np.minimum(keep, u*u*(3-2*u))
    return keep.astype('f')


def speed(signals, track, ids, city):
    """Reference interpolation responds to scene trends, never the switch impulse."""
    mode = city["ambient"]
    weights = {"dusk":[.94,.14,.50,.06,.29,6.],
               "dawn":[.78,.32,.88,.26,.45,3.],
               "night":[.32,.14,.24,.10,.22,2.0],
               "day":[.86,.44,.55,.22,.45,0.]}[mode]
    # Remove abrupt light contributions to the grade clock only. The source
    # and explicitly chosen keyframes stay intact.
    step = np.diff(signals,axis=0)
    for event in city["events"]:
        near = (ids[1:] >= event["start"]-1) & (ids[:-1] <= event["end"]+1)
        step[np.ix_(near,[1,3,5])] = 0
    cleaned = np.vstack([signals[0], signals[0]+np.cumsum(step,axis=0)])
    width = 2.4 if mode=="night" else 1.25
    filtered = gaussian_filter1d(median_filter(cleaned,size=(3,1),mode="nearest"),
                                 width,axis=0,mode="nearest")
    return np.linalg.norm(np.diff(filtered,axis=0)*weights,axis=1)


class Monitor:
    """Reuse registration frames for full-rate detection without decoding twice."""
    def __init__(self, n):
        self.rows = np.empty((n,182),dtype='f')
        self.done = np.zeros(n,dtype=bool)

    def observe(self,i,image):
        if not self.done[i]:
            self.rows[i] = light_map(image)
            self.done[i] = True

    def finish(self,a):
        if not self.done.all():
            raise ValueError("城市测光缺少源帧")
        n = len(self.rows)
        city = describe(a.light_track[1],self.rows,np.arange(n),a.mode=="moving")
        ids,track=a.light_track
        sampled=describe(track,self.rows[ids],ids,a.mode=="moving")
        city["sampled_kind"]=sampled["kind"]
        city["sampled_peaks"]=[e["peak"] for e in sampled["events"]]
        city["sampling_disagreement"]=sampled["kind"]!=city["kind"]
        if city["sampling_disagreement"]:
            print("城市抽样与逐帧判断不同，采用逐帧结果；请复核亮灯事件",flush=True)
        a.plan["scene"]["city"] = city
        if city["note"]:
            print(city["note"],flush=True)
        sigma = a.grade.config.get("sigma",5) if a.grade and a.grade.use_regions else a.defl_sigma
        a.light_guard = protection(n,city["events"],sigma)
        a.lock_guard = protection(n,city["events"],2,getattr(a,"win",0)//2)
        print(f"城市光线 {city['label']}，环境趋势 {LABELS[city['ambient']]}，"
              f"亮灯保护峰值帧 {[e['peak'] for e in city['events']]}",flush=True)
