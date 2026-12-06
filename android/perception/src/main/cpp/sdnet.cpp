#include "sdnet.h"

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "sdnet", __VA_ARGS__)
#else
#include <cstdio>
#define LOGI(...) (std::printf(__VA_ARGS__), std::printf("\n"))
#endif

#include <algorithm>
#include <chrono>
#include <cmath>

#include "cpu.h"
#include "gpu.h"
#include "mat.h"

#ifdef __ANDROID__
bool SDNet::load(AAssetManager* mgr, const char* param, const char* bin, int imgsz, int stride, int nc,
                 bool useGpu, int threads) {
    imgsz_ = imgsz;
    stride_ = stride;
    nc_ = nc;
    net_.clear();
    gpu_ = useGpu && ncnn::get_gpu_count() > 0;
    net_.opt = ncnn::Option();
    net_.opt.use_vulkan_compute = gpu_;
    net_.opt.num_threads = threads > 0 ? threads : ncnn::get_big_cpu_count();
    net_.opt.use_fp16_storage = true;
    net_.opt.use_fp16_arithmetic = true;
    net_.opt.use_int8_inference = true;
    if (net_.load_param(mgr, param) != 0 || net_.load_model(mgr, bin) != 0) return false;
    LOGI("loaded %s gpu=%d threads=%d", param, gpu_, net_.opt.num_threads);
    return true;
}
#endif

bool SDNet::loadFiles(const char* param, const char* bin, int imgsz, int stride, int nc, int threads) {
    imgsz_ = imgsz;
    stride_ = stride;
    nc_ = nc;
    gpu_ = false;
    net_.clear();
    net_.opt = ncnn::Option();
    net_.opt.use_vulkan_compute = false;
    net_.opt.num_threads = threads;
    return net_.load_param(param) == 0 && net_.load_model(bin) == 0;
}

std::vector<Detection> SDNet::detect(const unsigned char* rgba, int w, int h, int rowStride, int rotation,
                                     float confThresh, int topK) {
    auto t0 = std::chrono::steady_clock::now();

    // 1. Rotate to upright (no-op when the phone is in the camera's native landscape).
    const unsigned char* src = rgba;
    int uw = w, uh = h, ustride = rowStride;
    if (rotation % 360 != 0) {
        // ncnn kanna_rotate types: 6 = 90 cw, 3 = 180, 8 = 270 cw (EXIF convention)
        int type = rotation == 90 ? 6 : rotation == 180 ? 3 : 8;
        if (rotation == 90 || rotation == 270) std::swap(uw, uh);
        rotBuf_.resize((size_t)uw * uh * 4);
        ncnn::kanna_rotate_c4(rgba, w, h, rowStride, rotBuf_.data(), uw, uh, uw * 4, type);
        src = rotBuf_.data();
        ustride = uw * 4;
    }

    // 2. Top-left letterbox to imgsz x imgsz with value 114, RGB 0..255 (normalization is in the graph).
    const float scale = (float)imgsz_ / (float)std::max(uw, uh);
    const int nw = (int)std::lround(uw * scale), nh = (int)std::lround(uh * scale);
    ncnn::Mat resized = ncnn::Mat::from_pixels_resize(src, ncnn::Mat::PIXEL_RGBA2RGB, uw, uh, ustride, nw, nh);
    ncnn::Mat in;
    ncnn::copy_make_border(resized, in, 0, imgsz_ - nh, 0, imgsz_ - nw, ncnn::BORDER_CONSTANT, 114.f);

    // 3. Inference.
    ncnn::Extractor ex = net_.create_extractor();
    ex.input("in0", in);
    ncnn::Mat out;
    ex.extract("out0", out);  // [nc+4, H, W]

    // 4. Decode: 3x3 peak picking on heatmaps (replaces NMS), then box from log-wh + offset.
    const int H = out.h, W = out.w;
    std::vector<Detection> dets;
    dets.reserve(64);
    for (int c = 0; c < nc_; ++c) {
        const float* hm = out.channel(c);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const float v = hm[y * W + x];
                if (v < confThresh) continue;
                bool peak = true;
                for (int dy = -1; dy <= 1 && peak; ++dy) {
                    const int yy = y + dy;
                    if (yy < 0 || yy >= H) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int xx = x + dx;
                        if (xx < 0 || xx >= W || (dx == 0 && dy == 0)) continue;
                        if (hm[yy * W + xx] > v) { peak = false; break; }
                    }
                }
                if (!peak) continue;
                const int i = y * W + x;
                const float bw = std::exp(((const float*)out.channel(nc_))[i]) * stride_;
                const float bh = std::exp(((const float*)out.channel(nc_ + 1))[i]) * stride_;
                const float cx = (x + ((const float*)out.channel(nc_ + 2))[i]) * stride_;
                const float cy = (y + ((const float*)out.channel(nc_ + 3))[i]) * stride_;
                Detection d;
                d.x1 = std::max(0.f, (cx - bw / 2) / scale);
                d.y1 = std::max(0.f, (cy - bh / 2) / scale);
                d.x2 = std::min((float)uw, (cx + bw / 2) / scale);
                d.y2 = std::min((float)uh, (cy + bh / 2) / scale);
                d.score = v;
                d.cls = c;
                if (out.c >= nc_ + 9) {  // 3D heads: (sin, cos) of alpha, then log size ratios
                    d.alpha = std::atan2(((const float*)out.channel(nc_ + 4))[i], ((const float*)out.channel(nc_ + 5))[i]);
                    d.dl = ((const float*)out.channel(nc_ + 6))[i];
                    d.dw = ((const float*)out.channel(nc_ + 7))[i];
                    d.dh = ((const float*)out.channel(nc_ + 8))[i];
                }
                dets.push_back(d);
            }
        }
    }
    if ((int)dets.size() > topK) {
        std::partial_sort(dets.begin(), dets.begin() + topK, dets.end(),
                          [](const Detection& a, const Detection& b) { return a.score > b.score; });
        dets.resize(topK);
    }
    lastMs_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return dets;
}
