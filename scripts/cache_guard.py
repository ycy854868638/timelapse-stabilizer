"""Source provenance, integrity and read/write leases for linear RGB caches.

Never persist source listings in JSONL.
"""
import contextlib
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import threading
from pathlib import Path

if __package__:
    from . import runlog
else:
    import runlog

CACHE_ENGINE = "linear-rgb-v2"


def current_engine():
    version = "unknown"
    try:
        from importlib.metadata import version as distribution_version
        version = distribution_version("rawpy")
    except Exception:
        pass
    return f"{CACHE_ENGINE}+rawpy-{version}"


def color_settings(info):
    return {key:info.get(key,default) for key,default in
            (("linear",None),("order","RGB"),("channels","RGB"),("transfer","linear"))}


def manifest(folder,names=None):
    """Hash every completed frame. A missing frame fails before any seal is written."""
    folder = Path(folder)
    paths = [folder/name for name in names] if names is not None else sorted(folder.glob("*.npy"))
    blocks = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda:handle.read(1<<20),b""):
                digest.update(chunk)
        blocks.append([path.name,path.stat().st_size,digest.hexdigest()])
    return blocks


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda:handle.read(1<<20),b""):
            digest.update(chunk)
    return digest.hexdigest()


_locks = threading.local()


def _held_locks():
    held = getattr(_locks,"state",None)
    if held is None:
        held = {}
        _locks.state = held
    return held


def cache_scope(root):
    """Resolve a cache/input/output path to the directory owning cache.json."""
    given = Path(root)
    if given.name == "linear":
        return given.parent.resolve()
    path = given.resolve()
    if path.name == "develop":
        return path
    if (path/"develop").is_dir():
        return (path/"develop").resolve()
    return path


def _lock_path(scope):
    folder = Path(tempfile.gettempdir())/"timelapse-stabilizer-locks"
    try:
        folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        st = folder.lstat()
    except OSError as exc:
        raise ValueError(f"无法建立缓存租约锁目录：{exc}") from exc
    if (stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode)
            or getattr(st,"st_file_attributes",0)&getattr(
                stat,"FILE_ATTRIBUTE_REPARSE_POINT",0)):
        raise ValueError("缓存租约锁目录无效，拒绝使用链接或非目录")
    if os.name != "nt":
        if hasattr(os,"getuid") and st.st_uid != os.getuid():
            raise ValueError("缓存租约锁目录属主无效")
        if st.st_mode & 0o022:
            raise ValueError("缓存租约锁目录可被其他用户写入，拒绝使用")
    key = os.path.normcase(str(Path(scope).resolve()))
    return folder/(hashlib.sha256(key.encode()).hexdigest()+".lock")


def _valid_lock_stat(st):
    if (stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode)
            or st.st_nlink != 1
            or getattr(st,"st_file_attributes",0)&getattr(
                stat,"FILE_ATTRIBUTE_REPARSE_POINT",0)):
        return False
    if os.name != "nt" and hasattr(os,"getuid") and st.st_uid != os.getuid():
        return False
    return True


def _acquire_lock(scope,mode,blocking):
    path = _lock_path(scope)
    try:
        existing = os.lstat(path)
    except FileNotFoundError:
        existing = None
    except OSError as exc:
        raise ValueError(f"无法建立缓存租约锁：{exc}") from exc
    if existing is not None and not _valid_lock_stat(existing):
        raise ValueError("缓存租约锁文件无效，拒绝使用链接或非普通文件")
    flags = os.O_RDWR|os.O_CREAT|getattr(os,"O_CLOEXEC",0)
    if hasattr(os,"O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path,flags,0o600)
    except OSError as exc:
        raise ValueError(f"无法建立缓存租约锁：{exc}") from exc
    try:
        if not _valid_lock_stat(os.fstat(fd)):
            raise ValueError("缓存租约锁文件无效，拒绝使用链接或非普通文件")
        try:
            current = os.lstat(path)
        except OSError as exc:
            raise ValueError(f"缓存租约锁文件无效：{exc}") from exc
        if (not _valid_lock_stat(current)
                or current.st_dev != os.fstat(fd).st_dev
                or current.st_ino != os.fstat(fd).st_ino):
            raise ValueError("缓存租约锁文件无效，拒绝使用链接或非普通文件")
    except BaseException:
        os.close(fd)
        raise
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd,0,os.SEEK_SET)
            while True:
                try:
                    msvcrt.locking(fd,msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK,1)
                    break
                except OSError as exc:
                    if blocking and getattr(exc,"errno",None) == 13:
                        continue
                    raise
        else:
            import fcntl
            operation = fcntl.LOCK_EX if mode == "exclusive" else fcntl.LOCK_SH
            if not blocking:
                operation |= fcntl.LOCK_NB
            while True:
                try:
                    fcntl.flock(fd,operation)
                    break
                except InterruptedError:
                    continue
    except OSError as exc:
        os.close(fd)
        raise ValueError("缓存正被其他任务使用（活动读取或写入），已拒绝并发清理或复用") from exc
    return fd


def _release_lock(fd):
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd,0,os.SEEK_SET)
            msvcrt.locking(fd,msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(fd,fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


@contextlib.contextmanager
def lease(root,mode="shared",blocking=False):
    """Cross-process cache lease; readers share, writers and cleaners are exclusive."""
    if mode not in ("shared","exclusive"):
        raise ValueError("缓存租约模式无效")
    scope = cache_scope(root)
    held = _held_locks()
    entry = held.get(scope)
    if entry is not None:
        if mode == "exclusive" and entry["mode"] != "exclusive":
            raise ValueError("当前任务已持有共享缓存租约，不能升级为独占")
        entry["count"] += 1
        try:
            yield scope
        finally:
            entry["count"] -= 1
        return
    fd = _acquire_lock(scope,mode,blocking)
    held[scope] = dict(mode=mode,count=1,fd=fd)
    try:
        yield scope
    finally:
        held.pop(scope,None)
        _release_lock(fd)


def find_cache_root(source,input_mode="auto"):
    root = Path(source).resolve()
    if (root/"cache.json").is_file():
        return root
    if root.name == "linear" and (root.parent/"cache.json").is_file():
        return root.parent
    if input_mode == "linear" and (root/"develop"/"cache.json").is_file():
        return root/"develop"
    return None


def is_source_file(path):
    """AppleDouble sidecars on external volumes share the photo extension."""
    return not path.name.startswith("._") and path.is_file()


def inventory(root,extensions):
    def key(p):
        return [int(x) if i%2 else x.casefold() for i,x in enumerate(re.split(r"(\d+)",p.name))]
    files = sorted((p for p in root.iterdir() if p.suffix[1:].lower() in extensions and is_source_file(p)),key=key)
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


def seal(info,snapshot,extension,limit,manifest=None):
    if manifest is None:
        stamp = dict(schema=2,extension=extension,limit=limit,settings=settings(info),**snapshot)
    else:
        stamp = dict(schema=3,extension=extension,limit=limit,settings=settings(info),**snapshot,
                     engine=current_engine(),color=color_settings(info),manifest=manifest)
    stamp["digest"] = digest(stamp)
    return stamp


def verify(info,names,extensions,a,root=None,verify_content=False):
    stamp = info.get("fingerprint")
    if "fingerprint" in info and (not isinstance(stamp,dict) or stamp.get("schema") not in (1,2,3)):
        raise ValueError("无法识别显影缓存指纹，请重新显影")
    if stamp and (type(stamp.get("limit")) is not int or stamp["limit"]<0):
        raise ValueError("缓存截取范围无效")
    sealed = bool(stamp and stamp["schema"] in (2,3))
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
    if stamp and stamp["schema"]==3:
        blocks = stamp.get("manifest")
        count = info.get("count")
        expected = [f"{i:06d}.npy" for i in range(count)] if type(count) is int and count>0 else []
        valid = (isinstance(blocks,list) and len(blocks)==len(expected) and
                 all(isinstance(entry,list) and len(entry)==3 and entry[0]==expected[i]
                     and type(entry[1]) is int and entry[1]>=0 and
                     isinstance(entry[2],str) and re.fullmatch(r"[0-9a-f]{64}",entry[2])
                     for i,entry in enumerate(blocks)))
        if not valid:
            raise ValueError("显影缓存逐帧完成清单不完整，请重新显影")
        if stamp.get("engine")!=current_engine():
            problems.append("显影引擎或解码器版本已变")
        if stamp.get("color")!=color_settings(info):
            problems.append("缓存颜色设置已变")
        if root is not None:
            linear = Path(root)/"linear"
            for name,size,expected_hash in blocks:
                path = linear/name
                try:
                    stat = path.stat()
                except OSError as exc:
                    raise ValueError(f"显影缓存帧文件缺失 {name}，请重新显影") from exc
                if not path.is_file() or stat.st_size != size:
                    raise ValueError(f"显影缓存帧大小不符 {name}（不是标记尺寸的 uint16 RGB 数据），请重新显影")
                if verify_content and _file_hash(path) != expected_hash:
                    raise ValueError(f"显影缓存内容校验失败 {name}，请重新显影")
    if stamp and stamp["schema"]==1:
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
