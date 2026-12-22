"""Source provenance for linear RGB caches. Never persist source listings in JSONL."""
import hashlib
import json
import re
import sys
from pathlib import Path

if __package__:
    from . import runlog
else:
    import runlog


def inventory(root,extensions):
    def key(p):
        return [int(x) if i%2 else x.casefold() for i,x in enumerate(re.split(r"(\d+)",p.name))]
    files = sorted((p for p in root.iterdir() if p.suffix[1:].lower() in extensions and p.is_file()),key=key)
    entries = []
    for p in files:
        st = p.stat()
        entries.append((p.name,st.st_size,st.st_mtime_ns))
    return files,dict(source_count=len(files),source_bytes=sum(e[1] for e in entries),
                      source_mtime_max=max((e[2] for e in entries),default=0),
                      source_hash=hashlib.sha256(json.dumps(entries,separators=(",",":")).encode()).hexdigest())


def settings(info):
    return {key:info.get(key) for key in ("margin","align","wb","size","count","start","stride")}


def digest(stamp):
    payload = {k:v for k,v in stamp.items() if k!="digest"}
    data = json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def seal(info,snapshot,extension,limit):
    stamp = dict(schema=2,extension=extension,limit=limit,settings=settings(info),**snapshot)
    stamp["digest"] = digest(stamp)
    return stamp


def verify(info,names,extensions,a):
    stamp = info.get("fingerprint")
    if "fingerprint" in info and (not isinstance(stamp,dict) or stamp.get("schema") not in (1,2)):
        raise ValueError("无法识别显影缓存指纹，请重新显影")
    if stamp and (type(stamp.get("limit")) is not int or stamp["limit"]<0):
        raise ValueError("缓存截取范围无效")
    sealed = bool(stamp and stamp["schema"]==2)
    if sealed and stamp.get("digest")!=digest(stamp):
        raise ValueError("缓存指纹校验失败，显影参数或原片清单已被更改，请从 RAW 重新显影")
    margin,align = info.get("margin",0),info.get("align")
    if type(margin) not in (int,float) or not 0<=margin<.25:
        raise ValueError("缓存 margin 参数无效")
    if align is not None and not (isinstance(align,list) and len(align)==4 and
            all(type(v) in (int,float) for v in align) and
            0<=align[0]<align[2]<=1 and 0<=align[1]<align[3]<=1):
        raise ValueError("缓存 align 必须为有效归一化矩形")
    problems = []
    if stamp and not sealed:
        for key,value in (("margin",margin),("align",align)):
            if value and getattr(a,key,None) is None:
                problems.append(f"旧版指纹缺少独立校验，请核实并显式指定 --{key}")
    if stamp and stamp.get("settings")!=settings(info):
        problems.append("显影参数或尺寸记录有变")
    override = getattr(a,"cache_source",None)
    raw = info.get("source")
    origin = override or (Path(raw) if isinstance(raw,str) and raw else None)
    # Do not dereference UNC/device paths supplied by an imported manifest.
    if not origin or not origin.is_absolute() or origin.drive.startswith(chr(92)*2) or not origin.is_dir():
        problems.append("原片目录不可用，可用 --cache-source 指定迁移后的目录")
    else:
        ext = stamp.get("extension") if stamp else None
        if ext and ext not in extensions:
            raise ValueError("缓存扩展名记录无效")
        files,current = inventory(origin,{ext} if ext else extensions)
        start,stride = info.get("start",0),info.get("stride",1)
        if type(start)!=int or type(stride)!=int or start<0 or stride<1:
            raise ValueError("缓存起始帧或步长无效")
        if stamp:
            if current["source_count"]!=stamp.get("source_count"):
                problems.append(f"原片 {stamp.get('source_count')} → {len(files)} 帧")
            elif any(stamp.get(k)!=v for k,v in current.items()):
                problems.append("原片名称、字节数或修改时间有变")
        chosen = files[start::stride]
        if stamp and stamp.get("limit"):
            chosen = chosen[:stamp["limit"]]
        if not stamp and len(chosen)>len(names):
            problems.append("旧缓存帧数与原片不同，无法核实当时的截取范围")
        if [p.name for p in chosen]!=names:
            problems.append("注册表与当前原片序列不一致")
    for key in ("align","margin","wb"):
        expected = getattr(a,key,None)
        if expected is not None and info.get(key)!=expected:
            problems.append(f"--{key} 与缓存不符")
    if not sealed:
        print("旧缓存无完整指纹，只能核对现有记录，无法追溯同名替换。",file=sys.stderr)
    if problems:
        note = "缓存与当前素材不匹配（"+"，".join(problems)+"）"
        if not getattr(a,"allow_cache_mismatch",False):
            raise ValueError(note+"，请改用原片目录，去掉 --input linear 并重新显影")
        print("警告，已显式允许复用。"+note,file=sys.stderr)
        runlog.event("warning",artifact="cache",mismatch=True)
    return "override" if problems else ("verified" if sealed else "legacy")
