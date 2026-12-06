#include "sdlane.h"

#include <chrono>

#include "cpu.h"
#include "gpu.h"
#include "mat.h"

#ifdef __ANDROID__
bool SDLane::load(AAssetManager* mgr, const char* param, const char* bin, int w, int h, bool useGpu, int threads) {
    w_ = w;
    h_ = h;
    net_.clear();
    net_.opt = ncnn::Option();
    net_.opt.use_vulkan_compute = useGpu && ncnn::get_gpu_count() > 0;
    net_.opt.num_threads = threads > 0 ? threads : ncnn::get_big_cpu_count();
    net_.opt.use_fp16_storage = true;
    net_.opt.use_fp16_arithmetic = false;  // softmax heads: keep the math in fp32
    net_.opt.use_int8_inference = true;
    return net_.load_param(mgr, param) == 0 && net_.load_model(mgr, bin) == 0;
}
#endif

std::vector<float> SDLane::run(const unsigned char* rgba, int w, int h, int rowStride, int rotation) {
    auto t0 = std::chrono::steady_clock::now();
    const unsigned char* src = rgba;
    int uw = w, uh = h, ustride = rowStride;
    if (rotation % 360 != 0) {
        int type = rotation == 90 ? 6 : rotation == 180 ? 3 : 8;  // ncnn kanna_rotate (EXIF) types
        if (rotation == 90 || rotation == 270) std::swap(uw, uh);
        rotBuf_.resize((size_t)uw * uh * 4);
        ncnn::kanna_rotate_c4(rgba, w, h, rowStride, rotBuf_.data(), uw, uh, uw * 4, type);
        src = rotBuf_.data();
        ustride = uw * 4;
    }
    // stretched (no letterbox), RGB 0..255: normalization is inside the graph
    ncnn::Mat in = ncnn::Mat::from_pixels_resize(src, ncnn::Mat::PIXEL_RGBA2RGB, uw, uh, ustride, w_, h_);
    ncnn::Extractor ex = net_.create_extractor();
    ex.input("in0", in);
    ncnn::Mat out;
    ex.extract("out0", out);
    ncnn::Mat flat = out.reshape((int)(out.w * out.h * out.d * out.c));
    std::vector<float> v((const float*)flat.data, (const float*)flat.data + flat.w);
    lastMs_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return v;
}
