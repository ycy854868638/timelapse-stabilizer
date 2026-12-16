# timelapse-stabilizer

延时素材增稳与交付。把一组图片序列做成「山体完全静定」的延时片，并同时产出 **4K 母版** 和 **1080p 前后对比片**。

针对的问题：延时素材整体在缓慢漂移，山峰在画面里「呼吸」或跳动；Premiere 的变形稳定器（Warp Stabilizer）稳定之后整体稳了，山峰还在跳。

## 为什么它比变形稳定器可靠

| | 变形稳定器 | 本流程 |
|---|---|---|
| 运动估计范围 | 全画面，流动的云也在参与 | 只在 `--roi` 地形区内提特征 |
| 变换模型 | 子空间变形，网格 warp | 4 自由度刚性平移，山脊不会被扭 |
| 残余 seeing | 不处理 | 天际线掩膜内 21 帧时域平均，山体锁死 |

云在动会把变形稳定器带偏，网格 warp 又会让山脊自身形变，肉眼就会读成「山在跳」。这里两个坑都绕开了。

## 安装

```bash
pip install numpy opencv-python pillow imageio-ffmpeg scipy
```

## 用法

```bash
# 完整流程：4K30 母版 + 1080p 对比片
python scripts/timelapse.py run "D:/素材/延时01" --out "D:/交付/延时01"

# 只看抖动，不渲染（几秒出结果）
python scripts/timelapse.py probe "D:/素材/延时01"

# 只要稳定、不锁山（天空与云全部保留原始运动）
python scripts/timelapse.py run "D:/素材/延时01" --out "D:/交付/x" --no-lock
```

### 关键参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--roi x0 y0 x1 y1` | `0.05 0.40 0.95 0.78` | **最重要**。配准区，归一化坐标，必须落在真实地形上、把天空排除在外 |
| `--width` / `--height` | 3840 / 2160 | 输出分辨率 |
| `--fps` | 30 | 成片帧率 |
| `--bitrate` | `120M` | 母版码率 |
| `--level` | `6.2` | H.264 level |
| `--win` | 21 | 山体平均窗口（帧），跳得厉害就加大 |
| `--no-lock` | 关 | 跳过山体锁帧 |
| `--no-compare` | 关 | 不生成对比片 |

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
- 不处理亮度闪（云影扫过、曝光跳变）
