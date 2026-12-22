"""Resolve named, indexed, timestamped and unpaired JPEG look references."""
import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def timestamp(path):
    try:
        with Image.open(path) as im:
            tags = im.getexif()
            nested = tags.get_ifd(34665) if 34665 in tags else {}
            for k in (36867,36868,306):
                value = nested.get(k) or tags.get(k)
                if value:
                    try:
                        return dt.datetime.strptime(str(value).strip(chr(0)+" "),"%Y:%m:%d %H:%M:%S")
                    except ValueError:
                        continue
    except (OSError,ValueError,TypeError,KeyError,SyntaxError):
        pass
    return None


def sources(a,paths,kind):
    if kind!="linear":
        return paths
    folder = paths[0].parent.parent
    origin = getattr(a,"cache_source",None)
    if not origin:
        origin = json.loads((folder/"cache.json").read_text(encoding="utf-8-sig")).get("source")
    base = Path(origin) if origin else None
    with (folder/"registration.csv").open(encoding="utf-8-sig",newline="") as f:
        names = [Path(row["file"]).name for row in csv.DictReader(f)][:len(paths)]
    if base and base.is_absolute() and not base.drive.startswith(chr(92)*2):
        return [base/name for name in names]
    return [Path(name) for name in names]


def positions(flags,count,total):
    result = []
    for flag in flags or []:
        for token in flag.split(","):
            token = token.strip().lower()
            if token in ("first","last"):
                index = 0 if token=="first" else count-1
            elif token.isascii() and token.isdecimal():
                index = int(token)
            else:
                raise ValueError("--ref-at 需要 first、last 或从 0 开始的帧号")
            if not 0<=index<count or index in result:
                raise ValueError(f"--ref-at 帧号重复或越界，请使用 0 到 {count-1} 内的不同帧号")
            result.append(index)
    if len(result)>total:
        raise ValueError("--ref-at 数量超过参考 JPG 数量，请按文件名排序核对")
    return result


def assignment(path,lookup,paths,attempt,mode,only,explicit,times,tolerance):
    if explicit is not None:
        attempt["explicit"] = explicit
        return explicit,"explicit",None
    if mode in ("auto","name"):
        index = lookup.get(path.stem.casefold())
        if index is not None:
            return index,"name",None
        attempt["name"] = "no_match"
    if mode in ("auto","single"):
        if only:
            return 0,"single",None
        attempt["single"] = "multiple"
    if mode in ("auto","index"):
        number = re.match(r"^([0-9]+)",path.stem)
        if number and int(number[1])<len(paths):
            return int(number[1]),"index",None
        attempt["index"] = "out_of_range" if number else "no_digits"
    if mode in ("auto","exif"):
        instant = timestamp(path)
        if instant is None:
            attempt["exif"] = "no_exif"
        else:
            if not times:
                times.extend(timestamp(p) if p.is_absolute() else None for p in paths)
            nearest = sorted((abs((t-instant).total_seconds()),i) for i,t in enumerate(times) if t)
            if not nearest:
                attempt["exif"] = "no_source_time"
            elif nearest[0][0]>tolerance:
                attempt["exif"] = "too_far"
            elif len(nearest)>1 and nearest[0][0]==nearest[1][0]:
                attempt["exif"] = "ambiguous_time"
            else:
                return nearest[0][1],"exif",nearest[0][0]
    return None,None,None


REASONS = {"no_match":"原片无同名文件","multiple":"目录含多图","no_digits":"无前导数字",
           "out_of_range":"帧号越界","no_exif":"无 EXIF 时间","no_source_time":"原片无拍摄时间",
           "too_far":"拍摄时间超出容差","ambiguous_time":"拍摄时间并列","aspect_exceeded":"比例偏差超过 25%",
           "unaligned":"轮廓或明暗不一致","ambiguous":"多图无法唯一排序","duplicate":"多图指向同一帧",
           "no_match_frame":"无法确认对应帧","decode":"参考图解码失败"}


def describe(item):
    parts = [item["file"]]
    if "size" in item:
        parts.append(f"{item['size'][0]}×{item['size'][1]}，比例 {item['aspect_ratio']:.3f}，源片 {item['source_ratio']:.3f}，偏差 {item['ratio_deviation']:.1%}")
        parts[-1] += "（通过）" if item["ratio_deviation"]<=.25 else "（不通过）"
    parts.extend(REASONS.get(item[k],item[k]) for k in ("name","single","index","exif","reason") if k in item)
    if item.get("error"):
        parts.append(item["error"])
    if item.get("reason") in ("aspect_exceeded","decode"):
        parts.append("请重新导出可读且比例偏差不超过 25% 的 JPG")
    else:
        parts.append(f'若对应首帧，请单独指定 --references "{item["source"]}" --ref-at first')
    return "\n  ".join(parts)


def resolve(a,paths,kind,load):
    if __package__:
        from . import scene_grade as sg
    else:
        import scene_grade as sg
    folder = a.references.resolve()
    audit = a.reference_info = dict(requested_dir=str(folder),frames=[],attempts=[],unresolved=[])
    refs = [folder] if folder.is_file() else sorted(folder.iterdir(),key=lambda p:p.name.casefold())
    refs = [p for p in refs if p.is_file() and p.suffix.lower() in (".jpg",".jpeg")]
    if not refs:
        raise ValueError("--references 未找到 JPG，请指定一张参考图或独立目录")
    original = sources(a,paths,kind)
    lookup = {p.stem.casefold():i for i,p in enumerate(original)}
    if len(lookup)!=len(original):
        raise ValueError("同名原片不唯一，请分镜头整理")
    if kind=="jpg" and ({p.resolve() for p in original}&{r.resolve() for r in refs}):
        raise ValueError("请将参考 JPG 单独存放，不能直接使用输入序列本身")
    flags = positions(a.ref_at,len(paths),len(refs))
    times,options = [],[]
    a.ref_targets = {}
    first = load(0)
    for n,path in enumerate(refs):
        attempt = dict(file=path.name,source=str(path))
        audit["attempts"].append(attempt)
        i,method,delta = assignment(path,lookup,original,attempt,a.ref_match,len(refs)==1,
                                     flags[n] if n<len(flags) else None,times,a.ref_time_tolerance)
        try:
            ref,profile = sg.read_reference(path)
        except ValueError as exc:
            attempt.update(reason="decode",error=str(exc))
            continue
        index = 0 if i is None else i
        src = first if not index else load(index)
        h,w = ref.shape[:2]
        ratio,orig = w/h,src.shape[1]/src.shape[0]
        deviation = abs(ratio/orig-1)
        attempt.update(size=[w,h],aspect_ratio=ratio,source_ratio=orig,ratio_deviation=deviation)
        if deviation>.25:
            attempt.update(reason="aspect_exceeded")
            continue
        if i is None and (a.ref_match!="auto" or flags):
            attempt.update(reason="no_match_frame")
            continue
        aligned = True
        try:
            box,target = sg.reference_crop(src,ref)
            sg.fit(sg.reference_base(src,box,target,a.grade,index),target)
        except ValueError as exc:
            aligned = False
            attempt["alignment_note"] = str(exc)
            if method not in ("single","explicit"):
                attempt.update(reason="unaligned")
                continue
            # No geometric assertion or pixel-to-pixel fit for an external style target.
            box = [0.,0.,1.,1.]
            target = cv2.resize(ref,(480,max(1,round(480/ratio))),interpolation=cv2.INTER_AREA).astype("f")/255
        lab = cv2.cvtColor(np.rint(target*255).astype(np.uint8),cv2.COLOR_BGR2Lab)
        meta = dict(source=str(path),frame=index,matched_by=method,aspect_ratio=ratio,
                    ratio_deviation=deviation,align_ok=aligned,crop=box if aligned else None,
                    lab_median=np.median(lab.reshape(-1,3),axis=0).tolist(),time_delta_s=delta,
                    profile=profile,style_only=not aligned)
        scaled = cv2.resize(ref,(960,max(1,round(960/ratio))),interpolation=cv2.INTER_AREA) if aligned else None
        options.append((attempt,meta,box,target,scaled))
    # An unlabelled directory is never a timeline. Only accept a unique first-frame
    # match after both edge registration and lightness agreement have succeeded.
    anchored = [entry for entry in options if entry[1]["matched_by"]]
    a.matches,a.ref_samples,a.ref_meta = {},{},{}
    details = []
    for attempt,meta,box,target,scaled in options:
        i = meta["frame"]
        if not meta["matched_by"]:
            if anchored or len(options)!=1:
                attempt.update(reason="ambiguous")
                continue
            meta.update(matched_by="single",unique_first_alignment=True)
        if any(other[1]["frame"]==i and other[1]["matched_by"]=="explicit"
                                  for other in anchored):
            if meta["matched_by"]!="explicit":
                attempt.update(reason="duplicate")
                continue
        elif sum(other[1]["frame"]==i for other in anchored)>1:
            attempt.update(reason="duplicate")
            continue
        attempt.update(result="resolved_by_"+meta["matched_by"],frame=i)
        a.matches[i] = Path(meta["source"])
        a.ref_samples[i] = box,target
        a.ref_meta[i] = meta
        if scaled is not None:
            a.ref_targets[i] = scaled
        details.append(dict(frame=i,source_crop=meta["crop"],profile=meta["profile"],pixels=int(target.size//3)))
    audit["frames"] = [a.ref_meta[i] for i in sorted(a.matches)]
    for item in audit["attempts"]:
        if "reason" in item:
            item.update(result="unresolved",message=describe(item))
            audit["unresolved"].append(item)
    if not a.matches or any("explicit" in x for x in audit["unresolved"]):
        raise ValueError("参考图匹配失败，请核对对应帧和构图。"+chr(10)+chr(10).join(x["message"] for x in audit["unresolved"]))
    a.input_info["references"] = sorted(details,key=lambda x:x["frame"])
    for x in audit["unresolved"]:
        print("未采用参考图 "+x["message"],file=sys.stderr)
