"""Conservative cache reclamation for completed RAW sequence runs."""
import contextlib
import json
import os
import re
import shutil
import uuid
import stat
from pathlib import Path

if __package__:
    from . import tl_media, runlog, cache_guard
else:
    import tl_media, runlog, cache_guard


def linked(path):
    return path.is_symlink() or getattr(path,"is_junction",lambda:False)() or bool(
        getattr(path.lstat(),"st_file_attributes",0)&stat.FILE_ATTRIBUTE_REPARSE_POINT)


def safe_dir(path):
    path = path.absolute()
    if (not path.is_dir() or path==path.parent or path.resolve()==Path.home().resolve()
            or path.resolve()!=path or any(linked(p) for p in [path,*path.parents])):
        raise ValueError("拒绝根目录、用户目录、链接、重定向或无效目录")
    return path


def reject_sources(path):
    photos = tl_media.RAW_EXT | {"jpg","jpeg","tif","tiff","png"}
    if any(p.suffix[1:].lower() in photos and p.is_file() for p in path.iterdir()):
        raise ValueError("拒绝在含原片或照片的目录回收缓存")


def signature(path):
    st = path.lstat()
    if linked(path) or not stat.S_ISREG(st.st_mode) or st.st_nlink!=1:
        raise ValueError("缓存包含链接或非普通文件，拒绝回收")
    return st.st_dev,st.st_ino,st.st_mtime_ns,st.st_size


def plan(out):
    out = safe_dir(out)
    reject_sources(out)
    dev = safe_dir(out/"develop")
    folder = safe_dir(dev/"linear")
    marker = dev/"cache.json"
    for p in (marker,dev/"registration.csv",out/"analysis.json",out/"report.txt"):
        signature(p)
    meta = tl_media.read_config(marker)
    run = tl_media.read_config(out/"analysis.json")
    if "stopped_at" in run or run.get("delivery"):
        raise ValueError("该任务中断或未通过交付检查，保留全部缓存，请核对 report.txt")
    info = run.get("input",{})
    if (not isinstance(info,dict) or info.get("type")!="raw" or info.get("cache")!="develop"
            or info.get("count")!=meta.get("count") or info.get("size")!=meta.get("size")
            or run.get("frames")!=meta.get("count")):
        raise ValueError("未识别为本工具的完整 RAW 输出，拒绝回收")
    targets = sorted(folder.glob("*.npy"))
    if not targets:
        return []
    entries = [(p,signature(p)) for p in targets]
    if tl_media.cache_frames(marker,0)!=targets:
        raise ValueError("缓存清单发生变化")
    return entries


def clean(a):
    root = safe_dir(a.out or a.root)
    reject_sources(root)
    if a.root:
        dirs = [p for p in root.iterdir() if p.is_dir() and not linked(p)]
        for p in dirs:
            reject_sources(p)
        outputs = sorted(p for p in dirs if (p/"develop").is_dir())
        if not outputs:
            raise ValueError("没有找到包含 develop 的一级输出子目录")
    else:
        outputs = [root]
    with contextlib.ExitStack() as leases:
        # Hold an exclusive lease before preflight and keep it through unlink.
        for out in outputs:
            leases.enter_context(cache_guard.lease(out,"exclusive"))
        # Preflight the complete batch before any unlink. Never recurse or follow links.
        entries = []
        kept = 0
        for out in outputs:
            group = plan(out)
            kept += sum(p.is_file() for d in (out,out/"develop",out/"develop"/"linear")
                        for p in d.iterdir())-len(group)
            print(f"{out.name}  {len(group)} 帧  {sum(x[-1] for _,x in group)/2**30:.3f} GiB")
            entries.extend(group)
        total = sum(x[-1] for _,x in entries)
        print(f"共 {len(entries)} 个缓存文件，预计释放 {total/2**30:.3f} GiB，保留所查目录内 {kept} 个其他文件")
        runlog.event("result",artifact="cache",files=len(entries),cache_bytes=total,dry_run=not a.yes)
        if not a.yes:
            print("仅预览，未删除。定稿确认后可加 --yes。")
            return
        remove_entries(root,entries)


def remove_entries(root,entries,guard=None):
    removed = released = 0
    try:
        for path,expected in entries:
            if guard:
                guard()
            if safe_dir(path.parent)!=path.parent or signature(path)!=expected:
                raise ValueError("目录或缓存已发生变化，停止回收")
            path.unlink()
            removed += 1
            released += expected[-1]
    finally:
        free = shutil.disk_usage(root).free
        print(f"已回收 {removed} 个文件，合计 {released/2**30:.3f} GiB，磁盘剩余 {free/2**30:.2f} GiB")
        runlog.event("result",artifact="cache",removed=removed,removed_bytes=released,free_bytes=free)


def report(out,lines):
    try:
        dev = out/"develop"
        files = list((dev/"linear").glob("*.npy"))
        size = sum(p.stat().st_size for p in files)
        output = sum(p.stat().st_size for d in (out,dev) for p in d.iterdir() if p.is_file())
        seconds = tl_media.read_config(dev/"cache.json").get("develop_seconds")
        runlog.event("result",artifact="cache",cache_bytes=size,output_bytes=size+output,
                     files=len(files),rebuild_seconds=seconds)
        if size>=2**30:
            cost = f"本次显影耗时 {seconds/60:.1f} 分钟，可作重建参考" if seconds else "重建耗时未知"
            lines.extend([f"输出合计约 {(output+size)/2**30:.2f} GiB，其中显影缓存 {size/2**30:.2f} GiB（{len(files)} 帧）。{cost}。",
                          "二次调色、去闪和增稳可复用。原片或显影参数变动需重新显影。",
                          f'定稿后可预览回收清单  python scripts/timelapse.py clean --out "{out}"'])
    except (OSError,ValueError):
        runlog.event("warning",artifact="cache",reason="io_error")
        lines.append("缓存占用统计失败，文件已保留。")

COMPARE = {"compare-1080p.mp4","compare-1080p-from4k.mp4"}


def published(master,comparisons,owned):
    return dict(master=master.name,identity=list(signature(master)),owned_cache=owned,
                comparisons={p.name:list(signature(p)) for p in comparisons if p.name in COMPARE})


def finalize(a):
    if a.yes and a.decision!="final":
        raise ValueError("必须显式指定 --decision final 才能回收缓存，请先预览范围")
    out = safe_dir(a.out)
    reject_sources(out)
    with cache_guard.lease(out,"exclusive"):
        return _finalize(a,out)


def _finalize(a,out):
    try:
        for p in (out/"analysis.json",out/"report.txt"):
            signature(p)
        info = tl_media.read_config(out/"analysis.json")
    except (OSError,ValueError) as exc:
        raise ValueError("未找到完整的母版交付记录。请将 --out 指向 run 成功输出且包含 analysis.json 和 report.txt 的目录。") from exc
    record = info.get("published")
    if not isinstance(record,dict) or "stopped_at" in info or info.get("delivery") or not re.fullmatch(
            r"master-\d+x\d+-\d+p\.mp4",str(record.get("master",""))):
        raise ValueError("没有本版已发布的普通母版，请先完成交付，缓存已保留")
    master = out/record["master"]
    def guard():
        if not master.is_file() or safe_dir(out)!=out or list(signature(master))!=record.get("identity") or not master.stat().st_size:
            raise ValueError("母版已移动、更换或为空，停止定稿回收")
    guard()
    previous = {}
    status = out/"finalization.json"
    if status.exists():
        signature(status)
        previous = tl_media.read_config(status)
        if previous.get("identity")!=record["identity"]:
            raise ValueError("已有其他母版的定稿记录，停止操作")
        if previous.get("decision")=="final" and a.decision in ("adjust","later"):
            raise ValueError("已定稿，不能通过切换状态恢复已回收的缓存")
    if a.decision in ("adjust","later") and (a.remove_compare or a.yes):
        raise ValueError("继续调整或稍后处理时不允许删除参数")
    entries = []
    if a.decision in (None,"final"):
        if record.get("owned_cache"):
            entries = plan(out)
        if a.remove_compare:
            for name,expected in record.get("comparisons",{}).items():
                if name not in COMPARE:
                    raise ValueError("无法识别的对比片记录")
                path = out/name
                if not path.exists():
                    continue
                current = signature(path)
                if list(current)!=expected:
                    raise ValueError("对比片已变更，停止回收")
                entries.append((path,current))
        size = sum(st[-1] for _,st in entries)
        print(f"本次范围 {len(entries)} 个文件，合计 {size/2**30:.3f} GiB。"
              +("包括明确指定的本次对比片。" if a.remove_compare else "保留对比片。"))
        if not a.yes:
            print("仅预览。确认定稿后加 --decision final --yes 执行。")
            return
        if entries:
            remove_entries(out,entries,guard)
    guard()
    state = dict(decision=a.decision,identity=record["identity"],removed=len(entries),
                 removed_bytes=sum(st[-1] for _,st in entries))
    if previous.get("decision")=="final":
        state["removed"] += previous.get("removed",0)
        state["removed_bytes"] += previous.get("removed_bytes",0)
    staged = out/(".final-"+uuid.uuid4().hex+".tmp")
    f = staged.open("x",encoding="utf8")
    try:
        with f:
            json.dump(state,f,indent=2)
        os.replace(staged,status)
    finally:
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            runlog.event("warning",artifact="cache",reason="io_error")
    runlog.event("result",decision=a.decision,removed=len(entries))
    print({"final":"已定稿，保留原片、母版、调色和处理记录。",
           "adjust":"继续调整，保留所有缓存。","later":"稍后处理，保留所有缓存。"}[a.decision])
