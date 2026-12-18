# RAW 显影和整段调色

## 安装与来源

当前本地版已装入显影和调色模块。沿用已安装 rawpy 的 Python 环境即可。JPG、PNG、TIFF 没有指定 `--look` 时只需要原有依赖。单独安装时，在本技能根目录执行以下命令。

```powershell
python -m pip install -r requirements-raw.txt
python scripts/install_raw.py "D:/工具/raw-timelapse"
python tests/test_media.py
```

显影与调色复用 [RobertYang145635/raw-timelapse](https://github.com/RobertYang145635/raw-timelapse) 的 `skills/raw-timelapse/scripts/sequence.py` 和 `plan.py`。安装器从可信的本地副本读取这两个文件，调整模块导入及线程设置，放在 `scripts/_raw_engine`。该目录作为本地依赖排除在 Git 外。独立安装时可传入仓库根目录或技能目录。脚本不会从素材目录加载代码。测试使用自行生成的拜耳 DNG，编码数据送入空输出，不写视频。

## 素材入口

```powershell
# 抽样识别，不落盘缓存。probe 在原片上做全序列测量，会重复解码。
python scripts/timelapse.py inspect "D:/素材/镜头01"
# 只显影，宽度 1920 适合实验。省略 --width 时尽量保留原始分辨率。
python scripts/timelapse.py develop "D:/素材/镜头01" --out "D:/缓存/镜头01" --width 1920
python scripts/timelapse.py probe "D:/缓存/镜头01/linear"
# 明确需要对比片时，可直接从 RAW 或 JPG 出发
python scripts/timelapse.py run "D:/素材/镜头01" --out "D:/试片/镜头01" --look "references/look.json" --no-master
# 调色改版时复用打开过的原始显影缓存，输出另存
python scripts/timelapse.py run "D:/试片/镜头01/develop" --out "D:/试片/镜头01-v2" --look "D:/参数/v2.json" --no-master
```

- 默认按扩展名分流。RAW 例如 DNG、NEF、ARW、CR2、CR3、RAF、RW2、ORF。能否解码取决于机型、压缩方式和本机 rawpy/LibRaw。保留每段序列自己的目录。仅有同名 JPG 伴随 RAW 时，选 RAW 一次。不同名混放用 `--input raw` 或 `--input jpg`，多种 RAW 用 `--raw-ext NEF` 选一类。`jpg` 同样包含原来支持的 8 位 PNG 和 TIFF。RAW 解码失败时不自动换用 JPG。
- `run` 直接读取 RAW 时先在输出目录的 `develop` 下显影。缓存估算为宽 × 高 × 6 × 帧数个字节。6000×4000 的 1000 帧约需 144 GB。`--raw-width` 可缩小缓存。`run --width` 只决定输出宽度，需为增稳另留像素。正式交付前检查裁切后可用分辨率。
- 原始显影使用首帧相机白平衡并锁定整段。可提供 `--wb R G B G2` 或 look 顶层 `wb` 四个正值，命令行优先。白平衡改变需重新显影。`develop --look` 只读白平衡。`develop --align x0 y0 x1 y1` 和 `--margin 0.015` 可用于独立复核轻微漂移的三脚架素材。常规处理省略这两项，由增稳模块完成几何校正。经过预配准的缓存只能反映画面剩余的移动。
- 缓存目录下有 `cache.json`、`registration.csv`、`linear/000000.npy` 等。仅导入可信显影产生的线性 sRGB 基色 uint16、H×W×3、RGB 顺序的数据。可传根目录或 linear 子目录。核对上游格式标记、帧号、注册记录、尺寸、类型和通道数。单凭像素不能证明色彩空间或通道顺序。不要为来历不明的 NPY 补写标记。显影中断时请换新目录。
- 运动识别和配准使用显示代理。渲染从原始线性缓存重采样，应用线性光曝光和调色，然后用 16 位 BGR 向 10 位 SDR 编码器送帧。对比片为 8 位，RAW 上栏仅做基础显影和默认 SDR 映射，下栏取处理画面。涉及调色时 `--panel-mode both` 合并为一条。JPG 不传 `--look` 沿用原流程，传入后按 sRGB 反解再调色，无法恢复拍摄时已丢失的高光。

## 一段镜头一份 look

从 [中性配置](look.json) 开始，按需要添加字段。RAW 默认使用上游 SDR 曲线。JPG 默认按 sRGB 返回显示值。曝光与色彩增益为中性时，JPG 不额外套用 RAW 曲线。

```json
{
  "rgb_gain": [1.02, 1.0, 0.98],
  "static": [[0.20, 0.65, 0.39, 0.82]],
  "areas": {"wall": [0.60, 0.64, 0.82, 0.78]},
  "smooth_areas": {"wall": [10, 60, 5, 0.08]},
  "sigma": 5,
  "limit": 0.3,
  "sdr": {"ev": [[0, 0], [60, 0.15]]}
}
```

- 示例要求至少 61 帧，框选位置要按当前镜头重新确定。帧号从 0 开始。`crop` 在配准前按原图裁切。`static`、`areas`、`ridge` 等按增稳裁切后的画面标注，矩形顺序为左、上、右、下的 0～1 坐标。构图变化时注意固定区域可能扫过不同物体。移动延时通常省略固定区域。
- 不填 `static` 时保留原有自动去闪。指定后由上游 `plan.measure` 在稳定画面上测量曝光和红蓝色差，替代原有去闪。`sigma` 为平滑帧数，`limit` 为曝光补偿上限 EV。`smooth_areas` 依次填起止帧、平滑宽度和局部 EV 上限，名称必须对应 `areas`。`--no-deflicker` 关闭两种去闪，保留创意调色。`--defl-strength` 缩放去闪强度。区域模式的测量在 `run` 时执行，`probe` 只做几何检查。
- `rgb_gain` 是解码后 R、G、B 三通道正增益，RAW 和 JPG 通用。`sdr.ev` 是曝光档数，可用常数或递增的帧号、数值关键点。`sdr.curve` 可给出线性亮度到显示值的单调曲线，从横坐标 0 开始，显示值限定 0～1。
- 分区可选 `ridge` 折线从最左覆盖到最右，`feather` 控制羽化，`lit` 为线性亮度选区，`peak` 填中心和横纵半径。`sdr` 下可用 `sky`、`sun`、`shade`、`cloud`、`front`、`peak`、`warmth` 和 `detail` 控制区域曝光、暖色和细节。仅在轮廓能覆盖整段镜头时使用。
- `fps` 默认 30，命令行优先。兼容带 `hdr` 或 `proof_frames` 的调色文件，本流程不使用这两个字段。输出沿用 SDR Rec.709。变速、音轨、水印和 Dolby Vision 不在此入口处理。
- `analysis.json` 记录输入类型、白平衡、模式及曲线。`look.json` 和 `correction.npz` 记录参数和实际逐帧 RGB、局部补偿。区域去闪另有 `tracks.csv` 与 `jumps.json`，是上游测量值，未乘手动强度。验收时检查暗部、天空、受光边缘、首尾帧和光线变化区间。
