"""Shared end-of-run conclusions for the console and report.txt."""
import json
import tempfile
from pathlib import Path


def detail(ref):
    lines = []
    for item in ref.get("frames",[]):
        name = Path(item["source"]).name
        line = f"参考 {name} → 第 {item['frame']} 帧（从 0 起，{item['matched_by']}）"
        if item.get("delta_e00_median") is not None:
            origin = "解码母版" if item.get("measurement")=="decoded_master" else "编码前抽样"
            line += (f"，{origin} ΔE00 中位 {item['delta_e00_median']:.3f}，P90 {item['delta_e00_p90']:.3f}"
                     f"，仿色和时域锁帧前基线 {item['baseline_median']:.3f}，{item['judgement']}")
        elif item.get("reason"):
            line += "，"+item["reason"]
        lines.append(line)
    lines.extend("未采用 "+item["message"] for item in ref.get("unresolved",[]))
    return lines


def _references(ref,good,miss,act):
    if not ref:
        miss.insert(min(2,len(miss)),"仿色未请求，本次没有指定 --references。")
        return
    for item in ref.get("unresolved",[]):
        if item["reason"] in ("decode","aspect_exceeded"):
            act.append(f"重新导出 {item['file']}，请用可读且比例偏差不超过 25% 的 JPG。")
        else:
            act.append(f"{item['file']} 未认领，请单独指定该图并用 --ref-at 填写对应帧号（首帧用 first）。")
    for item in ref.get("frames",[]):
        name = Path(item["source"]).name
        where = f"{name}（第 {item['frame']} 帧，{item['matched_by']}）"
        if item.get("style_only") or item["matched_by"]=="single":
            act.append(f"请核对 {where}，未确认同机位，色差可能来自内容差异。")
        if item.get("style_only"):
            miss.append(f"{where} 只作风格参考，构图对不齐，无法逐像素比较。")
            continue
        if item.get("delta_e00_median") is None:
            miss.append(f"{where} 未评分，"+item.get("reason","未完成色差复核")+"。")
            continue
        if item.get("measurement")!="decoded_master":
            miss.append(f"{where} 未能复核母版，只有编码前的测量值。")
            continue
        median,base = item["delta_e00_median"],item["baseline_median"]
        score = f"仿色 {where} ΔE00 中位 {base:.3f} → {median:.3f}"
        if item["judgement"]=="pass" and median<base:
            good.append(score+"，五项判据通过。")
        else:
            reasons = dict(median="中位色差未达改善标准",smooth_p90="平滑后 P90 超过 16",
                           bias_b="局部黄蓝偏差超过 2.5",contrast=f"亮度对比度比值 {item['Lstd_ratio']:.3f} 低于 0.93",
                           black="暗部抬升超过 5")
            why = "、".join(reasons[k] for k,ok in item["checks"].items() if not ok)
            miss.append(score+"，"+(why or "无改善")+"。")


def _metrics(plan,good,miss,act):
    qc = plan.get("comparison",{})
    lamps = (plan.get("scene",{}).get("city") or {}).get("events")
    if not qc:
        miss.append("未复测，关闭了对比片或本次未开启复测。")
        act.append("请保留对比片，去掉 --no-compare 并加 --verify 复测。")
    elif not qc.get("processed"):
        miss.append("无法量化增稳与去闪，"+qc["status"]+"。")
    else:
        overall_worse = qc.get("status") == "变差"
        # 只有已测量的证据才能写入【已生效】。跟踪不足、模拟编码等状态
        # 即使部分指标变好，也只作未生效/待确认处理。
        measured_status = qc.get("status") in (None, "已测量", "无改善", "变差")
        warning_text = "；".join(qc.get("warnings") or [])
        for title,key,unit in (("增稳抖动","jitter_px","px"),("亮度波动","flicker_ev","EV")):
            old,new = qc["raw"][key],qc["processed"][key]
            value = f"{title} {old:g} → {new:g} {unit}"
            off = None
            if key=="flicker_ev" and (plan.get("strength")==0 or plan.get("deflicker")=="手动关闭"):
                off = "去闪强度为零（"+plan.get("deflicker","本次参数")+"）"
            if key=="jitter_px" and plan.get("static_guard",{}).get("locked"):
                off = "跟踪与静止抽样冲突，已停用几何补偿"
            if new<old and not off and not overall_worse and measured_status:
                good.append(value+"。")
                continue
            if overall_worse:
                reason = "变差" if new>=old else "整体复测为变差，不计为处理效果"
            elif not measured_status:
                reason = qc.get("status") or "复测状态未确认"
            else:
                reason = "无改善" if new>=old else "不计为处理效果"
            if lamps:
                reason += "，集中亮灯期间优先保留真实亮度变化，保护仅影响去闪和时域混合"
            if off:
                reason += "，"+off
            if warning_text:
                reason += "，"+warning_text
            miss.append(value+"，"+reason+"。")
    rows = plan.get("row_stabilization",{})
    windows = rows.get("windows",[])
    passed = sum(bool(x["accepted"]) for x in windows)
    if rows.get("active") and passed:
        good.append(f"分行补偿有 {passed}/{len(windows)} 个窗口通过改善验证。")
    elif rows:
        miss.append("分行补偿未应用，"+("没有通过验证的窗口。" if windows else "已关闭或缺少可靠窗口。"))
    if plan.get("lock") is False:
        reason = "移动镜头保留运镜" if plan.get("selected_mode")=="moving" else "未指定可靠区域、手动关闭或保护机制跳过"
        miss.append("山体时域锁帧关闭，"+reason+"。")


def summary(plan,stopped=None):
    good,miss,act = [],[],[]
    ref = plan.get("reference")
    if stopped:
        miss.append("处理停在"+stopped+"，本次未完成交付。")
        if plan.get("selected_mode")=="uncertain":
            act.append("请确认相机是否有意移动，再指定 --mode static 或 --mode moving。")
        elif not (ref and ref.get("unresolved")):
            act.append("请按上方错误提示核对输入与参数，使用新的 --out 目录重试。")
    elif not plan.get("published"):
        if plan.get("retained_master"):
            miss.append("正式母版未发布，已保留待确认文件 "+str(plan["retained_master"])
                        +"；需明确 --accept-quality 才保留正式母版。")
            _metrics(plan,good,miss,act)
            act.append("请复核画质证据；确认可接受后使用 --accept-quality 重跑并保留正式母版。")
        else:
            miss.append("母版未发布，"+("指定了 --no-master。" if plan.get("no_master") else "没有可核验的母版文件。"))
    else:
        _metrics(plan,good,miss,act)
    end = plan.get("endpoint") or {}
    if end.get("trusted") is False:
        show = lambda xy:f"{xy[0]:.1f}/{xy[1]:.1f}"
        estimates = [show(x["endpoint"]) for x in end.get("checks",[]) if x.get("endpoint")]
        point = show(end["track_xy"]) if end.get("track_xy") else "未知"
        last = plan.get("frames",1)-1
        act.append(f"端点自检不可信，轨迹 {point} px，估计 "+("、".join(estimates) or "不足")+
                   f"。请核查第 0、{last} 帧的地标，必要时重选 --roi。")
    state = plan.get("input",{}).get("cache_state")
    if state in ("legacy","override"):
        why = "旧缓存没有完整指纹" if state=="legacy" else "手动接受了缓存不匹配"
        act.append(why+"，请用 develop 从原片重建缓存。")
    _references(ref,good,miss,act)
    if stopped or not plan.get("published"):
        good.clear()
    groups = {"已生效":good,"未生效":miss,"需要你处理":act}
    plan["delivery_summary"] = groups
    lines = []
    for label,items in groups.items():
        lines.append("【"+label+"】")
        visible = items if len(items)<=4 else items[:3]+[f"…等 {len(items)} 项，请查看 analysis.json 的 delivery_summary。"]
        lines.extend("  "+item for item in (visible or ["无"]))
    return lines


def failure(a,error,version):
    plan = getattr(a,"plan",{}).copy()
    plan.pop("published",None)
    plan.update(version=version,stopped_at=a.run_stage)
    if hasattr(a,"input_info"):
        plan["input"] = a.input_info
    if hasattr(a,"reference_info"):
        plan["reference"] = a.reference_info
    elif getattr(a,"references",None):
        plan["reference"] = {"requested_dir":str(a.references)}
    lines = [f"版本 {version}","处理失败，"+(str(error) or "用户中断")]
    lines.extend(summary(plan,a.run_stage))
    report = "\n".join(lines)+"\n"
    root = getattr(a,"failure_dir",None)
    try:
        if root and (a.run_stage=="输入检查" or (a.run_stage=="输入、显影与参考图预检"
                     and not hasattr(a,"reference_info") and not (root/"develop").exists())):
            root.parent.mkdir(parents=True,exist_ok=True)
            root = Path(tempfile.mkdtemp(dir=root.parent,prefix=root.name+"-failed-"))
            print("诊断目录",root)
    finally:
        print(report,end="",flush=True)
    # Even if another run created a result during processing, never overwrite it.
    if root:
        root.mkdir(parents=True,exist_ok=True)
        if root.resolve()!=root:
            return
        if not (root/"analysis.json").exists():
            with (root/"analysis.json").open("x",encoding="utf8") as fp:
                json.dump(plan,fp,ensure_ascii=False,indent=2)
        with (root/"report.txt").open("x",encoding="utf8") as fp:
            fp.write(report)
