# timelapse-stabilizer

延时素材增稳与交付。把一组图片序列做成「山体完全静定」的延时片，并同时产出 **4K 母版** 和 **1080p 前后对比片**。

针对的问题：延时素材整体在缓慢漂移，山峰在画面里「呼吸」或跳动；Premiere 的变形稳定器（Warp Stabilizer）稳定之后整体稳了，山峰还在跳。

## 移动延时的区域跟踪与去闪

对大角度转弯、推近或带流云的城市镜头，可先用 `--mode moving --reg grid`。在首、中、末帧都能覆盖建筑或地面的区域设置 `--roi`，尽量避开天空、水面、树冠和车流。以下参数供试片时参考。

```powershell
python scripts/timelapse.py probe "D:/素材/航拍" --mode moving --reg grid --roi 0.08 0.42 0.92 0.78 --smooth 22 --no-scale-monotone
python scripts/timelapse.py run "D:/素材/航拍" --out "D:/交付/试片" --mode moving --reg grid --roi 0.08 0.42 0.92 0.78 --smooth 22 --no-scale-monotone --deflicker --no-master
```

- `grid` 逐帧均匀布点，剔除前后向光流不一致的点，降低局部运动的权重，再估计全局平移、旋转和缩放。网格仅用于取样，建筑保持整体几何形状。视差很大时不同距离的景物仍会有相对运动。累积变换只描述影像运动，不能用来推断真实飞行角度和距离。
- `probe` 与 `run` 使用相同配准和目标轨迹。中值滤波只作用于移动模式的目标路径，实测位移保留用于补偿。慢速经过画面边缘的建筑可用来检查首尾速度。转向中推近又拉远时可试 `--no-scale-monotone`。
- `--reg auto` 仍在原有 LK 和全画幅 ECC 中选择。需要明确排除云层时请指定 `grid`。下文早期测试来自旧版配准与渲染流程，仅作历史参考。
- `--no-master` 只渲染对比视频。上栏按相同画幅裁切原片，下栏应用处理，每栏 1920×1080。检查输出本身，跟踪同一批地物并比较去趋势后的位移和曝光增量。细节密集或闪烁轻微时用 `--compare-hq` 复核压缩影响（对比片码率上限由 30 提到 65 Mbps，可能增加播放负担）。弱闪烁素材可降低 `--defl-strength`，观察是否减少过度校正。


## 两套模式

| | `static`（默认） | `moving` |
|---|---|---|
| 相机 | 三脚架钉死 | 前飞、横移、滑轨、环绕 |
| 基准 | 锚定首帧 | 逐帧链式配准 + 轨迹低通 |
| 目标 | 完全静定 | 削掉高频抖动，保留飞行与转向 |
| 山体锁帧 | 可锁 | 强制关闭（构图一直在变） |

几百帧里位移只有几个到十几个像素 → `static`；几百像素的单调位移 → `moving`。用 `probe` 看 `dx/dy 范围` 判断。

**用之前先问用户是哪种延时**（三脚架固定 / 航拍移动），别猜：模式选反了，固定延时会被拆掉静定，移动延时会被锚死在原地。

## 为什么它比变形稳定器可靠

| | 变形稳定器 | 本流程 |
|---|---|---|
| 运动估计范围 | 全画面，流动的云也在参与 | 固定和 grid 使用 ROI，ECC 使用全画幅 |
| 变换模型 | 子空间变形，网格 warp | 相似变换（旋转 + 缩放 + 平移），山脊不会被扭 |
| 残余 seeing | 不处理 | 天际线掩膜内 21 帧时域平均，山体锁死 |

云在动会把变形稳定器带偏，网格 warp 又会让山脊自身形变，肉眼就会读成「山在跳」。这里两个坑都绕开了。

**旋转和缩放不能省。** 三脚架在风里会轻微转动，实测某素材旋转到 0.158°，换算到 4K 画幅就是两端各反向错位 6 px，肉眼读成「画面在左右摆」，只补平移修不好。本流程按完整相似变换补偿。

## 安装

```bash
pip install numpy opencv-python pillow imageio-ffmpeg scipy
```

## 用法

```bash
# 固定延时：4K30 母版 + 1080p 对比片
python scripts/timelapse.py run "D:/素材/延时01" --out "D:/交付/延时01"

# 移动/航拍延时：链式配准 + 轨迹平滑
python scripts/timelapse.py run "D:/素材/航拍01" --out "D:/交付/航拍01" --mode moving --smooth 15

# 只看抖动，不渲染（几秒出结果）
python scripts/timelapse.py probe "D:/素材/延时01"
python scripts/timelapse.py probe "D:/素材/航拍01" --mode moving

# 只要稳定、不锁山（天空与云全部保留原始运动）
python scripts/timelapse.py run "D:/素材/延时01" --out "D:/交付/x" --no-lock

# 山脊窄、下方云海在流动：只锁山脊那条带
python scripts/timelapse.py run "D:/素材/延时01" --out "D:/交付/x" --band 0.42 0.50

# 有亮度闪：先去闪再稳定
python scripts/timelapse.py run "D:/素材/延时01" --out "D:/交付/x" --deflicker
```

### 关键参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--roi x0 y0 x1 y1` | `0.05 0.40 0.95 0.78` | **最重要**。配准区，归一化坐标，必须落在真实地形上、把天空排除在外。moving 要避开画面边缘 |
| `--mode` | `static` | `static` 固定延时；`moving` 移动/航拍延时 |
| `--smooth` | 15 | 仅 moving：轨迹低通窗口（帧），越大越稳越吃画幅 |
| `--smooth-rs` | 0（=跟 `--smooth`） | 仅 moving：旋转/缩放单独的长窗口。1% 缩放误差在广角边缘就是 10 px，这两轴可以压得更狠 |
| `--median` | 5 | 移动模式目标轨迹中值滤波，0 关闭 |
| `--reg` | `auto` | `grid` 区域网格光流需显式指定。仅 moving 的配准。`auto`=开工前自检首末帧（缩放 + 相关系数）自动选：有推近/拉远→`lk`，否则→`ecc`。`ecc`=逐对 ECC 全画幅 + 长基线锚定。**「窗口加到 45 还是晃」的根因通常是链式配准挑错层**：实测一条 150 帧素材，链式末帧 −86 px、首末帧真值 −153 px，平滑后速度先反向 +0.27 再 −1.15；换 ECC 后单调、渲染实测方向反转 4→0 |
| `--ecc-motion` | `euclidean` | 仅 `--reg ecc`：`euclidean` 平移+旋转；素材本身在推近/拉远才用 `affine` |
| `--pan-ease` | 关 | 仅 moving：把低频速度顿挫（走着停一下再走）重铺成 smoothstep 匀化曲线，起终点不动 |
| `--zoom-extra` | 1.0 | 自动裁切之外再推近的倍数，用来剔掉画面底部的视差带（近景动得比远景快） |
| `--zoom-anchor AX AY` | `0.5 0.5` | 推近锚点；AY 调小＝取景上移 |
| `--no-scale-monotone` | 关 | 仅 moving：关掉缩放单调化 |
| `--redetect` | 30 | 仅 moving：每隔多少帧重提特征，抑制累积漂移（`lk` 用） |
| `--width` / `--height` | 3840 / 2160 | 输出分辨率 |
| `--fps` | 30 | 成片帧率 |
| `--bitrate` | `120M` | 母版码率 |
| `--level` | `6.2` | H.264 level |
| `--preset` | `medium` | x264 速度档 |
| `--panel-mode` | `source` | source 用原图面积滤波再增稳，resize 从母版画面缩小，both 同时输出 |
| `--win` | 21 | 山体平均窗口（帧），跳得厉害就加大 |
| `--no-lock` | 关 | 跳过山体锁帧 |
| `--band y0 y1` | 无 | 只在该纵向条带（0–1）内锁帧。山脊窄、下方是流动云海时必须用，否则整片云海会被时域平均糊掉 |
| `--deflicker` | 关 | 同一地物跨帧测光并抑制短期亮度与颜色闪烁，输出 exposure.csv |
| `--defl-strength` | 1 | 校正强度，0 到 1，弱闪烁可先试 0.5 |
| `--defl-sigma` | 10 | 去闪低通核（帧），小于 5 会把测量噪声也当闪来改 |
| `--defl-limit` | `0.5` | 单帧最大校正（EV） |
| `--no-compare` | 关 | 不生成对比片 |
| `--review` | 关 | 母版之外再压一份 4K 8bit、45 Mbps 的 review 文件。120 Mbps 10bit 母版在不少机器/手机上解码跟不上，播放掉帧会被误判成抖动 |

## 输出

- `master-3840x2160-30p.mp4` — 母版
- `compare-1080p.mp4` — 上下对比片（上=原始零处理，下=处理后）
- `shifts.csv` — 每帧位移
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

- 只吃 8bit 图片序列（JPG/PNG/TIFF）；RAW 需先导出
- 源是 8bit 进 10bit 容器不会变出更多精度，价值在编码端量化空间，天空渐变更难起色带
- High 10 显卡硬解不了，靠播放器软解或平台转码
- 掩膜按天际线切，山脊正上方贴着峰顶的云会被轻微抹平
- 云海当主体时不能默认锁帧，必须 `--band` 或 `--no-lock`；`--band` 对已压到亚像素级的素材收益很小（实测 200 帧：山脊闪烁 −3.9%、锐度 −1.1%）
- 不处理分区局部退光（日落时山体局部变暗那种），只做全局亮度与 R/B 漂移；分区校正仍需 raw-timelapse 那条线
- 去闪要开 `--deflicker`，默认不动亮度
- moving 模式不做山体锁帧，山脊自身的 seeing 抖动压不到亚像素；`--smooth` 会吃画幅（合成测试里平滑后只剩 3750×2108，出不了 4K），脚本会直接报可用尺寸
- moving 模式序列首尾有轻微软起软收；滚动快门错位与前飞视差相似变换修不掉
