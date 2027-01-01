"""Stable sub-code-value dither before 10-bit master conversion.

16-bit display BGR is quantized to 10-bit by ffmpeg (>>6 / rounded in tv range).
Adding one fixed, high-pass, zero-mean tile of +-32 16-bit units (0.5 of one
10-bit code value) before conversion breaks up banding without varying in time.
The tile is fixed in output coordinates so identical frames stay identical.
"""
import numpy as np

DITHER_POLICY = dict(
    domain="uint16 display BGR (full range)",
    amplitude_16bit=32,
    target_bits=10,
    pattern="fixed 128x128 high-pass tile in output coordinates",
    temporal="deterministic per pixel; no frame-dependent random seed",
    video_range="BT.709 limited range set by encoder",
    input_work="Frame.linear(): linear sRGB uint16 RGB; Grade.apply(): sRGB display",
)

def _tile():
    rng=np.random.default_rng(42173)
    n=rng.random((128,128),dtype=np.float32)
    # High-pass noise suppresses low-frequency patches. The tile is fixed in
    # output coordinates across frames to avoid temporal noise modulation.
    n=n-(np.roll(n,1,0)+np.roll(n,-1,0)+np.roll(n,1,1)+np.roll(n,-1,1))/4
    n=n-float(n.mean())
    return (n/max(float(np.max(np.abs(n))),1e-6)*32).astype("f")

_NOISE=_tile()

def dither_10bit(image):
    if image.dtype!=np.uint16 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError("10 位抖动需要 uint16 三通道图像")
    out=np.empty_like(image)
    xs=np.arange(image.shape[1])%128
    for y in range(0,image.shape[0],64):
        block=image[y:y+64]
        noise=_NOISE[np.arange(y,y+len(block))[:,None]%128,xs[None,:]]
        out[y:y+64]=np.clip(np.rint(block.astype("f")+noise[:,:,None]),0,65535).astype("uint16")
    return out
