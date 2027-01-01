# timelapse-stabilizer

输入单个镜头的 RAW、JPG、PNG、TIFF 序列或完整的线性显影缓存。自动识别输入格式、运动模式和去闪强度。可选一份 look.json 控制整段色彩。原图只读，输出到新目录。

[RAW 显影、缓存复用与调色配置](references/raw.md) · [中性 look.json](references/look.json)

## 按场景过渡的 JPG 参考图

自然、城市、星空采用独立的光线变化指标。自动识别与固定或移动增稳相互独立。单张参考允许改名，多张参考支持文件名、帧号、拍摄时间或显式指定。参见 [使用示例与限制](references/scene.md)。

城市光线进一步自动细分为日转夜、夜转日、集中亮灯、纯夜景及白天城市。集中亮灯附近自动减弱去闪和时域混合，无需提供参考图。多参考图时按城市光线类型调整过渡。详见 [城市亮灯保护](references/scene.md#城市亮灯保护)。

## 自动识别

```powershell
python scripts/timelapse.py inspect "D:/素材/镜头01"
python scripts/timelapse.py run "D:/素材/镜头01" --out "D:/试片/镜头01" --no-master
```

`inspect` 快速抽查整段，返回 JSON。默认最多取 33 个时间点，匹配失败的长间隔会增加中点。根据持续纹理选取区域，通过前后向光流和稳健相似变换估计平移、旋转和缩放。结合整个路径的跨度、抖动和换向决定处理方式。标签描述画面运动，无法区分真正静止的无人机和固定机位，也无法精确恢复物理航迹。

| selected_mode | 行为 |
|---|---|
| static | 锚定首帧。手动指定固定机位也默认不锁山。确认蒙版后用 `--lock` 或指定 `--band` |
| moving | 保留运镜，平滑轨迹。根据画面运动选择 grid、ecc 或 lk，移动模式不锁山 |
| uncertain | 跟踪证据不足、轻微漂移、帧数少于 8 或运动不规则。自动模式在编码前停止，确认意图后加 `--mode static` 或 `--mode moving` |

`probe` 做全序列配准和测光。自动去闪检查跟踪区域左右两侧是否同步出现快速亮度变化，证据不足时跳过。仅显式传入强度时也按指定值执行。检测区域持续变亮或变暗的慢趋势通常会保留，真实的快速光照变化仍可能被平滑。

`run` 执行相同决策，按安全裁切检查平滑参数。自动窗口造成画幅不足时尝试较短窗口。自动选择 grid 后跟踪点不足可重试 lk。手动指定的窗口和配准器不自动替换。识别为大幅转向时允许缩放换向。

默认复测解码后的母版与同裁切范围的原片。仅生成对比片时复测第一条对比片的上下栏。只要母版时使用 `--no-compare --verify`，单独指定 `--no-compare` 会跳过画质复测。在两个画面中重新跟踪地物，对相邻帧位移做 σ12 帧高通，计算水平及垂直标准差的平方和开方。跟踪点附近的亮度变化以 EV 表示，做 σ5 帧高通。复测覆盖率低于 90% 或少于 12 帧时不报告稳定性数值。结果只反映区域内的全局运动，强视差、运动物体和编码压缩都会影响估计。输出警告后保留结果供复核。

## 固定延时的分行增稳

固定模式的 `probe` 和 `run` 在首帧配准后，自动检查不同画面高度是否仍有不一致的抖动。先从多个区域跟踪长期稳定的纹理，再沿高度平滑拟合位移和横向变化。每个时间窗口留出约五分之一的跟踪点做验证。与原配准及单一平移相比，验证点的典型逐帧残差都至少下降 15% 才采用分行补偿。相邻窗口渐变混合，证据不足时退回原有首帧对齐。少于 12 帧不启用。

- 分行补偿与山体锁帧相互独立。前者只调整采样位置，后者会平均相邻帧。用 `--no-lock` 可以保留分行补偿同时关闭时域平均。只做原有全局对齐可同时加 `--no-row-stabilize --no-lock`。
- 算法在整幅图寻找分散的稳定点，`--roi` 用于原有全局配准和测光。大面积同步运动或背景纹理很少时，检查直线、屋顶或山脊是否变形。有问题时用 `--no-row-stabilize` 对照。启用后对比片下栏取自同一处理画面，`both` 合并为一条。
- 查看 analysis.json 的 `row_stabilization`。窗口帧号从 0 开始，end 不包含在内。before_px 和 after_px 为留出点在代理图上的逐帧位移均方根的中位数。验收时另看主体局部及问题时段，避免全片统计掩盖短时跳动。

## 首次运行

把技能解压到可写目录。初次安装完整依赖时，在技能根目录用 Windows PowerShell 执行 `.\start.cmd deblow --help`，macOS 执行 `sh start.sh deblow --help`。这一步只准备依赖并显示帮助，不处理素材。随后执行同一启动器的 `doctor` 子命令。首次运行需访问 PyPI 和 GitHub。启动器校验 uv，准备 Python 3.12 和独立的 `.runtime`，检查 RAW 模块及 FFmpeg 8 位和 10 位编码。Windows x64 使用已验证的依赖版本。后续复用环境。macOS 和 Windows ARM64 待实机验证。

执行下文示例时，Windows 将 `python scripts/timelapse.py` 替换为 `.\start.cmd`，macOS 替换为 `sh start.sh`。可直接运行任务，缺少依赖时会自动安装，独立视频修复会准备 PyAV。`doctor` 检查 Python 包，不会补装缺少的包，但可能首次下载 RAW 模块。离线检查需事先准备好环境和 RAW 模块，再设置 `TIMELAPSE_OFFLINE=1`，用已安装依赖的 Python 运行 `python scripts/timelapse.py doctor`。已有 Python 可沿用原命令。若首次联网中断，恢复网络后重试。缺少中文字体时对比片使用英文标注。

## 手动安装（可选）

```bash
python -m pip install -r requirements.txt
```

RAW 或 `--look` 请先在技能根目录安装依赖。

```bash
python -m pip install -r requirements-raw.txt
```

首次需要显影模块时自动从 [raw-timelapse](https://github.com/RobertYang145635/raw-timelapse/tree/49f5f5507f1317c10e6c6632f6affb419622809b) 下载 sequence.py 和 plan.py，分别校验 SHA-256，调整导入和线程设置后安装到 `scripts/_raw_engine`，随后继续任务。该目录需可写，已安装的模块会直接复用。可提前执行 `python scripts/install_raw.py`。网络受限时用 `python scripts/install_raw.py "D:/工具/raw-timelapse"` 从可信本地副本安装。用 `python tests/test_media.py` 验证。

## 用法

```bash
# 自动模式，默认输出 4K30 母版和上下对比片
python scripts/timelapse.py run "D:/素材/延时01" --out "D:/交付/延时01"

# 强制移动模式并指定平滑窗口
python scripts/timelapse.py run "D:/素材/航拍01" --out "D:/交付/航拍01" --mode moving --smooth 15

# 全序列测量，不渲染
python scripts/timelapse.py probe "D:/素材/延时01"
python scripts/timelapse.py probe "D:/素材/航拍01" --mode moving

# 只要稳定、不锁山（天空与云全部保留原始运动）
python scripts/timelapse.py run "D:/素材/延时01" --out "D:/交付/x" --no-lock

# 山脊窄、下方云海在流动：只锁山脊那条带
python scripts/timelapse.py run "D:/素材/延时01" --out "D:/交付/x" --mode static --band 0.42 0.50

# 有亮度闪：先去闪再稳定
python scripts/timelapse.py run "D:/素材/延时01" --out "D:/交付/x" --deflicker
```

### 关键参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--roi x0 y0 x1 y1` | 自动识别时按纹理选取 | 归一化左上、右下坐标。优先覆盖地形或建筑，避开云、水、车流 |
| `--mode` | auto | 自动识别，static 固定，moving 保留运镜 |
| `--smooth` | 自动 | 移动模式依据运动类型和长度决定，强制配准器和模式时默认 15 帧 |
| `--smooth-rs` | 0（=跟 `--smooth`） | 仅 moving：旋转/缩放单独的长窗口。1% 缩放误差在广角边缘就是 10 px，这两轴可以压得更狠 |
| `--median` | 5 | 移动模式目标轨迹中值滤波，0 关闭 |
| `--reg` | auto | 移动配准。grid 用区域光流拟合全局相似变换，lk 用链式跟踪，ecc 用全画幅相关性 |
| `--ecc-motion` | `euclidean` | 仅 `--reg ecc`：`euclidean` 平移+旋转；素材本身在推近/拉远才用 `affine` |
| `--pan-ease` | 关 | 仅 moving：把低频速度顿挫（走着停一下再走）重铺成 smoothstep 匀化曲线，起终点不动 |
| `--zoom-extra` | 1.0 | 自动裁切之外再推近的倍数，用来剔掉画面底部的视差带（近景动得比远景快） |
| `--zoom-anchor AX AY` | `0.5 0.5` | 推近锚点；AY 调小＝取景上移 |
| `--no-scale-monotone` | 关 | 仅 moving：关掉缩放单调化 |
| `--redetect` | 30 | 仅 moving：每隔多少帧重提特征，抑制累积漂移（`lk` 用） |
| `--width` / `--height` | 3840 / 2160 | 输出分辨率 |
| `--fps` | 30 | 成片帧率，也支持 `24000/1001` 等分数 |
| `--allow-upscale` | 关 | 明确允许母版超过裁切后的可用像素 |
| `--bitrate` | `120M` | 母版码率 |
| `--level` | `6.2` | H.264 level |
| `--preset` | `medium` | x264 速度档 |
| `--panel-mode` | `source` | source 用原图面积滤波再增稳，resize 从母版画面缩小，both 同时输出 |
| `--win` | 21 | 山体平均窗口（帧），跳得厉害就加大 |
| `--lock` / `--no-lock` | 不锁帧 | 固定机位显式开启或关闭山体锁帧 |
| `--exclude X0 Y0 X1 Y1` | 无 | 排除干扰区，使用归一化坐标，可重复 |
| `--pan-ease-allow-turnback` | 关 | 使用 `--pan-ease` 时允许匀化折返轨迹 |
| `--band y0 y1` | 无 | 只在该纵向条带（0–1）内锁帧。山脊窄、下方是流动云海时必须用，否则整片云海会被时域平均糊掉 |
| `--deflicker` / `--no-deflicker` | 自动 | 强制开启或关闭全局曝光和颜色校正 |
| `--defl-strength` | 自动 | 0 至 1，显式指定时覆盖自动估计。--no-deflicker 优先 |
| `--defl-sigma` | 10 | 去闪低通核（帧），小于 5 会把测量噪声也当闪来改 |
| `--defl-limit` | `0.5` | 单帧最大校正（EV） |
| `--no-compare` | 关 | 不生成对比片 |
| `--verify` / `--no-verify` | 除 `--no-compare` 外默认开启 | 复测解码母版，无母版时复测对比片 |
| `--accept-quality` | 关 | 用户明确接受未复测或画质告警时允许保留正式母版 |
| `--compare-hq` | 关 | 码率上限由 30 提升至 65 Mbps，便于检查密集楼群和弱闪烁 |
| `--review` | 关 | 母版之外再压一份 4K 8bit、45 Mbps 的 review 文件。120 Mbps 10bit 母版在不少机器/手机上解码跟不上，播放掉帧会被误判成抖动 |

## 输出

- `master-3840x2160-30p.mp4` — 母版
- `compare-1080p.mp4` — 上下对比片（上为原片或 RAW 基础显影，下为处理后）
- `shifts.csv` — 每帧位移
- `analysis.json` — 选型、裁切及启用复测时的测量结果
- `exposure.csv` — 去闪开启时的逐帧曝光校正
- `median-reference.jpg` — 时间中值图，云被抹净的干净山体
- `skyline-preview.jpg` / `mountain-mask.png` — 天际线与羽化掩膜，用来确认掩膜没切错
- `report.txt` — 本次参数与统计

## 交付规格

默认按 `8KRAW H264 10bit SDR.epr` 的格式出片。`.epr` 的参数名是空字符串、只存数字 ID，但四字符标识码可以直接解出来：

| epr 对象 | 值 | 解码 | 对应 ffmpeg |
|---|---|---|---|
| Obj98 | 1297101856 | `MP4 ` | `.mp4` 封装 |
| Obj45 | 1635148593 | `avc1` | `-c:v libx264` |
| Obj64 / Obj65 | 4 / 62 | High 10 / Level 6.2 | `-profile:v high10 -level 6.2` |
| Obj99 | 1398031392 | `STD ` = SDR | bt709 三件套 + `-color_range tv` |
| Obj82-84 | 2 / 120 / 120 | VBR 120 Mbps | `-b:v 120M -maxrate 120M` |
| — | 1094796064 | `AAC ` | 序列无音轨，跳过 |

## 已知限制

- RAW 机型与压缩方式受本地 rawpy/LibRaw 支持范围限制。JPG、PNG 和 TIFF 按 8 位 sRGB 读取
- 源是 8bit 进 10bit 容器不会变出更多精度，价值在编码端量化空间，天空渐变更难起色带
- High 10 显卡硬解不了，靠播放器软解或平台转码
- 掩膜按天际线切，山脊正上方贴着峰顶的云会被轻微抹平
- 云海当主体时建议保持默认不锁帧，确需锁山时用 `--band` 限定范围；`--band` 对已压到亚像素级的素材收益很小（实测 200 帧：山脊闪烁 −3.9%、锐度 −1.1%）
- 分区去闪使用固定矩形与羽化。光斑移动、复杂轮廓和明显视差需要逐镜头复核
- moving 模式不做山体锁帧，山脊自身的 seeing 抖动压不到亚像素；`--smooth` 会吃画幅（合成测试里平滑后只剩 3750×2108，出不了 4K），脚本会直接报可用尺寸
- 全局相似变换只能减轻滚动快门错位和前飞视差。

## review-v11-revised

增加参考帧驱动的局部明暗细节调整，保留原始纹理。调整量通过留出样本筛选，实际效果待验收。

## review-v11-fixed

本版调整仿色偏差、母版量化抖动与移动画幅边界，增加 XMP 保存提示。效果待实拍验收。

## review-v10-fixed

合并 V9 参考图与报告需求和 V10 对 V8 的复核整改。普通 run 请用全新独立输出目录。report.txt 和控制台结尾按已生效、未生效、需要你处理分组，完整列表见 analysis.json 的 delivery_summary。未发布母版不计为有效交付。配置或缓存被拒时在安全位置单独记录诊断，原输出不覆盖。异常报告不授权回收。

    python scripts/timelapse.py inspect "D:/素材/镜头01" --references "D:/参考/改名.jpg"
    python scripts/timelapse.py inspect "D:/素材/镜头01" --references "D:/参考/首尾" --ref-at first,last

单张风格参考无法确认同机位时应复核色偏。核查 reference.frames，逐张区分解码母版、编码前抽样和不可比图像。对不上构图时不做逐像素拟合。完整口径见 [参考图调色](references/scene.md)。

大幅转向时多条端点估计可能同时偏低。trusted=false 时请人工复核地景，报告中的轨迹值和估计值都不能当作独立真值。本版保留原移动配准算法。固定星空地景的实测与抽样跨度均小于 5 像素时不报百分比。

用 python scripts/timelapse.py --version 核对版本。自动移动模式在 960 宽代理上抽取最多 7 对相邻帧，以区域角点拟合作对照，比较 Grid 和 ECC 在中心与四个分区的位移偏差。至少一半抽样且覆盖七成有效对照、中位偏差不超过 25% 才参与选择。最终首末互配按原图中心计算，以相互一致的唯一多数估计复核，冲突无多数时保留人工复核标志，可信偏差超过 25% 则在编码前退出。星空地景跨度另按 1920 宽抽样比较。单次自检无法证明全程无漂移。

参考图转到 sRGB 后只对拟合样本做画幅对齐。480 像素宽样本拟合分位数基础曲线与 33³ 三维色表，不能还原任意局部蒙版。普通母版以 `analysis.json` 的 `published` 为交付依据。进程正常退出也可能只保留 `unchecked-` 文件。未复测或画质告警时，先核对 `quality` 和 `delivery_decision`，不要把未发布文件当成成片。只有用户明确接受风险后才可用 `--accept-quality` 另存重跑。该参数不能跳过完整性检查。

实拍回归由豆包设置 TIMELAPSE_REVIEW_ROOT 为新输出父目录，再运行 python tests/test_review_v3.py -v。按版本、机位、帧数和场景定位 02、06 默认未仿色完整输出。多份候选可设 TIMELAPSE_REVIEW_02 和 TIMELAPSE_REVIEW_06 指定子目录。未设置时跳过两项实拍检查，跳过不算验收通过。母版规格另查实际码流。

过曝扩展仍冻结。普通 run 不加载局部压光模块，移动核对及显式仿色有独立更新。仅在用户明确要求局部压光时使用 run --deblow、指定 --deblow-region 或调用独立 deblow，详见 SKILL.md。

豆包用新建的 D 盘本轮输出父目录 作为 TIMELAPSE_REVIEW_ROOT，保留 02 和 06 默认未仿色结果。TIMELAPSE_V5_CORE 指向包含 core_v5/scripts 的解包父目录，按交接清单逐个模块执行单测，冻结期只核查过曝默认关闭，不运行过曝功能用例。缺少快照时只检查内部旁路，不能证明与扩展前逐位一致。另行复测 04 集中亮灯保护与 05，指标无改善不得记作通过。

新显影缓存复用前检查来源、显影参数和记录。clean --out 指向完整 RAW 输出，clean --root 扫描一级输出目录。默认仅预览，--yes 才回收。详见 references/raw.md。

普通成片成功发布后，由 Skill 说明缓存大小并询问定稿选择。命令行本身不阻塞等待。以下命令仅针对同一交付目录，选择其一。

    python scripts/timelapse.py finalize --out "D:/交付/镜头01"
    python scripts/timelapse.py finalize --out "D:/交付/镜头01" --decision adjust
    python scripts/timelapse.py finalize --out "D:/交付/镜头01" --decision later
    python scripts/timelapse.py finalize --out "D:/交付/镜头01" --decision final --yes

第一条只预览。finalize 只有同时指定 --decision final 和 --yes 才执行回收。单独 --yes 会报错。最后一条确认定稿，回收本次自建且通过核对的显影缓存。对比片默认保留，单独明确删除时另加 --remove-compare。新入口依赖 v8 的母版发布记录。旧版缓存仍按 clean 流程处理。普通编码异常退出时仅清理本次暂存媒体，复测失败的 unchecked 文件保留供排查。强制终止进程或断电可能留下暂存文件。
