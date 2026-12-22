# 运行日志与 AI 排错

版本 review-v10-fixed。JSONL 格式版本 schema=1。每行一个 UTF-8 JSON 对象，写完即刷新。默认位置为当前用户的 ~/.timelapse-stabilizer/logs，无自动上传或清理。日志目录若位于源、参考或目标目录内，或无法写入，程序会提示并继续原流程。

    python scripts/timelapse.py inspect "D:/素材/镜头01" --log-dir "D:/测试日志"
    python scripts/timelapse.py probe "D:/素材/镜头01" --no-log

按 stderr 中的 run-log 文件名取本次日志。不要把并发运行的记录混在一起。按 run_id 分组、按 seq 排序，utc 为 UTC 时间，elapsed_ms 是自运行开始的单调时钟累计耗时。各阶段 duration_ms 包含内部调用，不能直接相加。

1. 先查 finish。缺失可能是进程中断或日志写入失败。success 只表示命令返回，不能替代质量验收。
2. 从第一条 error 查看 stage、module、line、error_type 和 reason。异常向上抛出可能留下多条记录。查看后续 warning、blocked 及 finish 判断是否回退成功。call 和 return 对应关键函数边界。
3. 查看 input、decision、trajectory、deflicker、crop、ground_check。相对误差以小数表示，null 表示无读数或字段被过滤。仅实际执行的阶段有记录。
4. 查看 encoder_start、progress、encoder_exit 和 quality。比较上下栏 jitter 像素与 flicker EV。result 记录输出类别或测量摘要。缓存成功不代表整段编码成功。quality 的 short 只表示帧数检查。
5. 日志不采集原始命令行、文件路径、素材名、环境变量、图像、原始异常消息或 FFmpeg 原文。涉及路径的旧控制台与报告不在本日志保护范围内。参数解析之前的错误、帮助及版本查询不生成日志。

验收由豆包在日志版工作树执行 python -m unittest discover -s tests -p test_runlog.py -v。另按需抽查真实运行中的编码退出码与复测结果。

按 event 选取记录。progress 的 frame 是已完成帧数（从 1 开始），total 为总数，percent 为百分比。crop 的 x0、y0 是裁切左上角。错误记录独立使用 event=error，调用栈逐层上抛时可出现多条，finish 记录最终状态。quality 的 delta（像素）和 flicker_delta（EV）为处理后减处理前，负值为改善。已测量不代表两项都改善。无改善（unchanged）表示抖动未下降、未越过原告警阈值。严重告警仍阻断发布。

## 可选局部压光

仅显式开启后生成 deblow_report.json 和 deblow_frames.csv。--report 指定独立目录，默认序列用输出目录，视频用输出文件名去扩展名后加 _report 的目录。--no-log 只关闭运行 JSONL。报告含文件名和位置坐标，分享前脱敏。

- frames、fps、size 为帧数、帧率和宽高。params 为实际参数，reference.lab_median 为参考 Lab 中位值（8 位编码）。audio 区分序列、无音轨、压缩音频载荷已核对。
- CSV 从第 0 帧开始，det=0 包括沿用旧框的帧，连续漏检最多沿用 4 帧。detect.failed_frames_detail 列出漏检帧，failure_rate 为比例，max_jump_px 为有效框中心最大跳距。手动框命中不代表检测成功。
- clip_before_pct、clip_after_pct 是命中框内三通道均至少 250/255 的逐帧占比均值，单位 %。target_l_median 为命中框内 region_L_median 的时间中位数。core_l60_median 是核心区 output_core_L（第 60 百分位）的时间中位数。以上均为编码前数据，需另查成片。
- scale 记录范围与相邻变化的中位数、最大值。progress 每 30 帧记录耗时和剩余秒数，未知总帧数时估计为空。elapsed_s 截至写报告，最终发布状态另看退出码和目标文件。

## v7 缓存

clean 默认不生成日志。显式给 --log-dir 后，result 记录 dry_run、files 和 cache_bytes，执行后另记 removed、removed_bytes、free_bytes。显影耗时为 rebuild_seconds，按本次耗时估算。run 新建缓存时记录 output_bytes（主输出及显影缓存文件合计约值）。允许缓存不符时记录 mismatch。日志不含源文件指纹、白平衡数组或原片列表。

## v8 定稿

finalize 默认不写 JSONL，可指定 --log-dir。finalization.json 记录当前普通母版的文件标识、定稿决定与累计回收量。只有实际执行后才更新，预览不会修改定稿记录。result 的 removed 为本次文件数。analysis.json 的 endpoint.checks 逐路给出状态，bridge_support 表示支持两条分段特征估计的光流路径数。证据不足时 relative_error 为空。

## V10 交付与隐私

ground_check 记录实际跨度和抽样跨度。两者都小于 5 像素时 status 为 not_required，relative_error 为空。reference_qc 只记录汇总判定、色差中位和 P90。完整参考图名、路径、逐图原因及动作留在本地 analysis.json 与 report.txt，不加入 JSONL。故障诊断也可能含路径，分享给第三方前先脱敏。终端提示的 -failed- 目录与普通输出分开，不用于清理或定稿。
