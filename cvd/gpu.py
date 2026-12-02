"""CUDA acceleration: availability, kernels, real-time CLAHE.

Import :mod:`cvd.capture` first - initialising CUDA moves the process
onto the discrete GPU and breaks Desktop Duplication otherwise.
"""

import numpy as np

from .log import log

CUPY_AVAILABLE = False
GPU_MESSAGE = ""
GPU_ERROR = None       # technical detail, shown on demand
cp = None
try:
    import cupy as cp  # noqa: F811
    # The first allocation is what actually loads the CUDA runtime, so a
    # broken installation surfaces here rather than mid-stream.
    # Deterministic data: cp.random would load cuRAND, a 57 MB library
    # nothing else in the system needs (and the GPU exe leaves out).
    _t = (cp.arange(512 * 512, dtype=cp.float32) % 255).reshape(512, 512)
    _ = cp.asnumpy(cp.matmul(_t, _t))
    cp.cuda.Stream.null.synchronize()
    CUPY_AVAILABLE = True
    GPU_MESSAGE = "GPU готовий"
    log("gpu warm-up done")
except ImportError as e:
    # Two very different situations share this exception type: CuPy is
    # genuinely absent, or it is installed but its CUDA libraries cannot
    # be loaded (wrong cupy-cudaXXx build, old driver, copied .venv).
    GPU_MESSAGE = ("CuPy встановлено, але CUDA не завантажується"
                   if cp is not None else "CuPy не встановлено — режим CPU")
    GPU_ERROR = f"{GPU_MESSAGE}: {e}"
    log(f"gpu unavailable: {e}")
except Exception as e:
    GPU_MESSAGE = f"GPU недоступний ({type(e).__name__}) — режим CPU"
    GPU_ERROR = f"{type(e).__name__}: {e}"
    log(f"gpu init failed: {type(e).__name__}: {e}")


# The generic path (cast to float32 -> matmul -> clip -> cast back) needs
# two temporary float32 buffers; at 4K that is ~95 MB written and read
# twice, and memory bandwidth, not arithmetic, dominates. This kernel
# reads uint8 and writes uint8 in a single pass, which is what a
# real-time filter needs.
_CVD_KERNEL_SRC = r'''
extern "C" __global__
void cvd_transform(const unsigned char* src, unsigned char* dst,
                   const float* m, const int n)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const int p = i * 3;
    const float c0 = src[p], c1 = src[p + 1], c2 = src[p + 2];
    float o0 = m[0] * c0 + m[1] * c1 + m[2] * c2;
    float o1 = m[3] * c0 + m[4] * c1 + m[5] * c2;
    float o2 = m[6] * c0 + m[7] * c1 + m[8] * c2;
    dst[p]     = (unsigned char)fminf(fmaxf(o0, 0.0f), 255.0f);
    dst[p + 1] = (unsigned char)fminf(fmaxf(o1, 0.0f), 255.0f);
    dst[p + 2] = (unsigned char)fminf(fmaxf(o2, 0.0f), 255.0f);
}
'''

# The costly part of real-time CLAHE at 4K is the per-pixel application,
# not the statistics: the 8x8 LUT grid is built on a 1/8-scale luminance
# copy on the CPU (~4 ms, correlation 0.999 vs cv2.createCLAHE) and only
# the bilinear lookup runs per pixel here. The LUT yields a luminance
# gain applied to all three channels, which preserves chroma ratios
# without a full LAB round trip.
_CLAHE_KERNEL_SRC = r'''
extern "C" __global__
void clahe_apply(unsigned char* img, const float* luts,
                 const int w, const int h,
                 const int gx, const int gy, const int n)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const int x = i % w, y = i / w;
    const int p = i * 3;
    const float b = img[p], g = img[p + 1], r = img[p + 2];
    const float l = 0.114f * b + 0.587f * g + 0.299f * r;

    float txf = ((float)x + 0.5f) * gx / w - 0.5f;
    float tyf = ((float)y + 0.5f) * gy / h - 0.5f;
    int x0 = (int)floorf(txf), y0 = (int)floorf(tyf);
    float fx = txf - x0, fy = tyf - y0;
    int x1 = min(max(x0 + 1, 0), gx - 1);
    int y1 = min(max(y0 + 1, 0), gy - 1);
    x0 = min(max(x0, 0), gx - 1);
    y0 = min(max(y0, 0), gy - 1);
    fx = fminf(fmaxf(fx, 0.0f), 1.0f);
    fy = fminf(fmaxf(fy, 0.0f), 1.0f);

    int li = (int)(l + 0.5f);
    li = min(max(li, 0), 255);
    float v00 = luts[(y0 * gx + x0) * 256 + li];
    float v01 = luts[(y0 * gx + x1) * 256 + li];
    float v10 = luts[(y1 * gx + x0) * 256 + li];
    float v11 = luts[(y1 * gx + x1) * 256 + li];
    float nl = (v00 * (1.0f - fx) + v01 * fx) * (1.0f - fy)
             + (v10 * (1.0f - fx) + v11 * fx) * fy;

    float gain = (l > 1.0f) ? (nl / l) : 1.0f;
    img[p]     = (unsigned char)fminf(fmaxf(b * gain, 0.0f), 255.0f);
    img[p + 1] = (unsigned char)fminf(fmaxf(g * gain, 0.0f), 255.0f);
    img[p + 2] = (unsigned char)fminf(fmaxf(r * gain, 0.0f), 255.0f);
}
'''

CVD_KERNEL = None
CLAHE_KERNEL = None

if CUPY_AVAILABLE:
    try:
        CVD_KERNEL = cp.RawKernel(_CVD_KERNEL_SRC, 'cvd_transform')
        # Compile now so failures surface at startup, not mid-stream.
        CVD_KERNEL((1,), (4,), (cp.zeros((4, 3), cp.uint8),
                                cp.empty((4, 3), cp.uint8),
                                cp.asarray(np.eye(3, dtype=np.float32).ravel()),
                                4))
        cp.cuda.Stream.null.synchronize()
        log("cuda kernel compiled")
    except Exception as e:
        CVD_KERNEL = None
        log(f"cuda kernel unavailable: {type(e).__name__}")
    try:
        CLAHE_KERNEL = cp.RawKernel(_CLAHE_KERNEL_SRC, 'clahe_apply')
        CLAHE_KERNEL((1,), (4,), (cp.zeros((2, 2, 3), cp.uint8),
                                  cp.asarray(np.tile(
                                      np.arange(256, dtype=np.float32), 64)),
                                  2, 2, 8, 8, 4))
        cp.cuda.Stream.null.synchronize()
        log("clahe kernel compiled")
    except Exception as e:
        CLAHE_KERNEL = None
        log(f"clahe kernel unavailable: {type(e).__name__}")


def clahe_luts(frame_bgr, gx=8, gy=8, clip_limit=2.0, step=8):
    """8x8 grid of CLAHE LUTs from a strided (cheap) luminance copy."""
    small = frame_bgr[::step, ::step]
    lum = (0.114 * small[:, :, 0] + 0.587 * small[:, :, 1]
           + 0.299 * small[:, :, 2]).astype(np.uint8)
    h, w = lum.shape
    ys = np.linspace(0, h, gy + 1).astype(int)
    xs = np.linspace(0, w, gx + 1).astype(int)
    luts = np.empty((gy, gx, 256), np.float32)
    for j in range(gy):
        for i in range(gx):
            tile = lum[ys[j]:ys[j + 1], xs[i]:xs[i + 1]]
            if tile.size == 0:
                luts[j, i] = np.arange(256, dtype=np.float32)
                continue
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float32)
            limit = max(1.0, clip_limit * tile.size / 256.0)
            excess = np.maximum(hist - limit, 0).sum()
            hist = np.minimum(hist, limit) + excess / 256.0
            cdf = np.cumsum(hist)
            luts[j, i] = ((cdf - cdf[0])
                          / max(cdf[-1] - cdf[0], 1e-6) * 255.0)
    return luts


def clahe_kernel_apply(img_gpu, luts_gpu, w, h, gx=8, gy=8):
    """Apply the CLAHE LUT grid in place on GPU."""
    n = w * h
    threads = 256
    CLAHE_KERNEL(((n + threads - 1) // threads,), (threads,),
                 (img_gpu, luts_gpu, w, h, gx, gy, n))


def cvd_kernel_apply(src_gpu, dst_gpu, matrix_bgr, n_pixels):
    """Apply a 3x3 BGR matrix on GPU, uint8 in / uint8 out."""
    m_flat = cp.asarray(np.ascontiguousarray(matrix_bgr, dtype=np.float32)
                        .ravel())
    threads = 256
    CVD_KERNEL(((n_pixels + threads - 1) // threads,), (threads,),
               (src_gpu, dst_gpu, m_flat, n_pixels))
