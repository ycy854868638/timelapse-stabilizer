"""City-only light transitions and protection against smoothing real switch-ons."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter


def _alignment_feature(bgr):
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (320, max(1, round(320*h/w))),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype('f')
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    return cv2.GaussianBlur(mag, (0, 0), 1.5)


def _phase_shift(reference_bgr, image_bgr):
    """估计当前帧相对参考背景的平移，返回把当前帧对齐到参考图的 (dx, dy)。"""
    ref = _alignment_feature(reference_bgr)
    cur = _alignment_feature(image_bgr)
    window = cv2.createHanningWindow((ref.shape[1], ref.shape[0]), cv2.CV_32F)
    try:
        (sx, sy), response = cv2.phaseCorrelate(ref, cur, window)
    except cv2.error:
        return (0.0, 0.0), 0.0
    if not np.isfinite([sx, sy, response]).all() or response < .05:
        return (0.0, 0.0), float(max(0.0, response) if np.isfinite(response) else 0.0)
    scale_x = image_bgr.shape[1] / ref.shape[1]
    scale_y = image_bgr.shape[0] / ref.shape[0]
    # phaseCorrelate 返回当前图相对参考图的平移，反向平移即可对齐到参考图。
    return (-float(sx)*scale_x, -float(sy)*scale_y), float(response)


def align_background(reference_bgr, image_bgr, shift=None):
    """把当前帧按背景平移对齐到共同坐标，新入画内容不参与固定灯格。"""
    if shift is None:
        shift, _ = _phase_shift(reference_bgr, image_bgr)
    dx, dy = float(shift[0]), float(shift[1])
    h, w = image_bgr.shape[:2]
    if abs(dx) < .25 and abs(dy) < .25:
        return image_bgr.copy(), (0.0, 0.0)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    aligned = cv2.warpAffine(image_bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return aligned, (dx, dy)


def light_map(bgr, ambient_bgr=None):
    """Tile occupancy from the strongest channel, including saturated blue LEDs."""
    bgr = cv2.resize(bgr, (640,360), interpolation=cv2.INTER_AREA)
    peak = bgr.max(axis=2).astype('f')
    background = cv2.GaussianBlur(peak, (0,0), 6)
    # Soft thresholds avoid switching whole banks of windows at a single code value.
    emission = np.clip((peak-90)/75,0,1)*np.clip((peak-background-18)/45,0,1)
    tiles = cv2.resize(emission, (20,12), interpolation=cv2.INTER_AREA)
    source = bgr if ambient_bgr is None else cv2.resize(ambient_bgr, (640,360),
                                                         interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    return np.r_[tiles[3:].ravel(), np.median(gray[:155]), np.median(gray[205:])]


def observe_sequence(images, moving=False):
    """对采样帧序列做背景对齐后生成灯区观测；静止序列保持原采样。"""
    if not images:
        return np.empty((0, 182), dtype='f')
    rows = [light_map(images[0])]
    if not moving:
        for image in images[1:]:
            rows.append(light_map(image))
        return np.stack(rows)
    reference = images[0]
    prev = images[0]
    total = np.zeros(2)
    for image in images[1:]:
        step, response = _phase_shift(prev, image)
        if response >= .05:
            total += np.asarray(step)
        aligned, _ = align_background(reference, image, tuple(total))
        rows.append(light_map(aligned, ambient_bgr=image))
        prev = image
    return np.stack(rows)


def estimate_moving(images):
    """用抽样帧的背景位移粗判横移/转动，供自动 inspect 在选择机位前使用。"""
    if len(images) < 3:
        return False
    step = max(1, len(images)//8)
    shifts = []
    for i in list(range(0, len(images)-step, step)):
        (dx, dy), response = _phase_shift(images[i], images[i+step])
        if response >= .05:
            shifts.append(np.hypot(dx, dy))
    return bool(shifts and np.median(shifts) > max(4.0, .008*images[0].shape[1]))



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
    events = sorted(events,key=lambda e:e["peak"])
    for event in events:
        event.update(_event_evidence(observations, event, moving))
    return events


def _event_evidence(observations, event, moving):
    """检测窗口同时给出天空、路面环境变化与事件置信度。"""
    n = len(observations)
    w = min(9, max(3, n//22))
    peak = int(event.get("peak", 0))
    start = int(event.get("start", peak))
    end = int(event.get("end", peak))
    left = observations[max(0, start-w):start, -2:]
    right = observations[min(n, end+1):min(n, end+1+w), -2:]
    if len(left) and len(right):
        pre = np.median(left, axis=0)
        post = np.median(right, axis=0)
        sky_delta, road_delta = float(post[0]-pre[0]), float(post[1]-pre[1])
    else:
        sky_delta = road_delta = 0.0
    baseline = .86 if moving else .58
    needed = 9 if moving else 4
    strength = float(event.get("score", 0.0))
    tiles = int(event.get("tiles", 0))
    persistence = min(1.0, (end-start+1)/max(1, w))
    score_conf = min(1.0, strength/max(baseline, 1e-6))
    tile_conf = min(1.0, tiles/max(needed, 1))
    # Broad simultaneous sky and road lift is an exposure change, lower confidence.
    ambient_lift = max(0.0, min(sky_delta, road_delta))
    ambient_penalty = min(.35, ambient_lift/40.0)
    confidence = float(np.clip(.45*score_conf+.35*tile_conf+.20*persistence-ambient_penalty,
                               0.0, 1.0))
    return dict(sky_delta=round(sky_delta, 3), road_delta=round(road_delta, 3),
                confidence=round(confidence, 3),
                evidence=dict(score=round(strength, 4), tiles=tiles,
                              persistence=round(persistence, 3),
                              moving=bool(moving)))


def edit_events(events, add=None, remove=None):
    """允许人工增删亮灯保护区间；返回按峰值排序的新列表。"""
    result = [dict(event) for event in events]
    for spec in remove or []:
        if isinstance(spec, dict):
            peak, start, end = spec.get("peak"), spec.get("start"), spec.get("end")
        else:
            peak = start = end = int(spec)
        kept = []
        for event in result:
            overlap = (start is not None and end is not None
                       and event.get("start", event["peak"]) <= end
                       and event.get("end", event["peak"]) >= start)
            if (peak is not None and event.get("peak") == peak) or overlap:
                continue
            kept.append(event)
        result = kept
    for spec in add or []:
        if isinstance(spec, dict):
            item = dict(spec)
            start = int(item.get("start", item.get("peak", 0)))
            end = int(item.get("end", start))
            peak = int(item.get("peak", (start+end)//2))
        else:
            values = list(spec)
            if len(values) == 1:
                start = end = peak = int(values[0])
            elif len(values) == 2:
                start, end = map(int, values)
                peak = (start+end)//2
            else:
                start, peak, end = map(int, values[:3])
            item = {}
        start, end = min(start, end), max(start, end)
        peak = max(start, min(end, peak))
        item.update(start=start, peak=peak, end=end, type=item.get("type", "manual"),
                    tiles=int(item.get("tiles", 0)), score=float(item.get("score", 0.0)),
                    sky_delta=float(item.get("sky_delta", 0.0)),
                    road_delta=float(item.get("road_delta", 0.0)),
                    confidence=float(item.get("confidence", 1.0)),
                    evidence=dict(item.get("evidence", {}), manual=True))
        result.append(item)
    return sorted(result, key=lambda e: e["peak"])


def describe(track, observations, ids, moving=False, add_events=None, remove_events=None):
    ambient = baseline(track)
    events = detect(observations, moving)
    if add_events or remove_events:
        events = edit_events(events, add=add_events, remove=remove_events)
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
    def __init__(self, n, moving=True):
        self.rows = np.empty((n,182),dtype='f')
        self.done = np.zeros(n,dtype=bool)
        self.moving = bool(moving)
        self.reference = None
        self.previous = None
        self.total_shift = np.zeros(2)
        self.shifts = np.zeros((n,2),dtype='f')
        self.responses = np.zeros(n,dtype='f')

    def observe(self,i,image):
        if not self.done[i]:
            if not self.moving:
                aligned = image
                self.responses[i] = 1.0
            elif self.reference is None:
                self.reference = image.copy()
                aligned = image
                self.responses[i] = 1.0
            else:
                step, response = _phase_shift(self.previous, image)
                if response >= .05:
                    self.total_shift += np.asarray(step)
                self.responses[i] = response
                aligned, applied = align_background(self.reference, image,
                                                    tuple(self.total_shift))
                self.shifts[i] = applied
            self.rows[i] = light_map(aligned, ambient_bgr=image)
            self.previous = image
            self.done[i] = True

    def finish(self,a):
        if not self.done.all():
            raise ValueError("城市测光缺少源帧")
        n = len(self.rows)
        moving = bool(getattr(self, "moving", a.mode=="moving"))
        city = describe(a.light_track[1],self.rows,np.arange(n),moving)
        ids,track=a.light_track
        sampled=describe(track,self.rows[ids],ids,moving)
        city["sampled_kind"]=sampled["kind"]
        city["sampled_peaks"]=[e["peak"] for e in sampled["events"]]
        city["sampling_disagreement"]=sampled["kind"]!=city["kind"]
        city["tracking"]=dict(method="background_alignment" if moving else "fixed_tiles",
                              max_shift_px=round(float(np.abs(self.shifts).max()),2),
                              median_response=round(float(np.median(self.responses[1:]))
                                                    if n>1 else 1.0,3))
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
        for event in city["events"]:
            print(f"  亮灯事件 帧 {event['start']}–{event['end']} 峰值 {event['peak']}，"
                  f"天空 {event.get('sky_delta',0):+.1f} / 路面 {event.get('road_delta',0):+.1f}，"
                  f"置信度 {event.get('confidence',0):.2f}",flush=True)
