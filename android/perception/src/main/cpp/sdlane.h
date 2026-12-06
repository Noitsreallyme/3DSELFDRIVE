// SDLane runtime: stretch-resize the upright frame to the model input and return the raw,
// already-softmaxed output (decoded in LaneDetector.kt, mirroring train/lane_model.py decode()).
#pragma once

#include <vector>

#include "net.h"

#ifdef __ANDROID__
#include <android/asset_manager.h>
#endif

class SDLane {
public:
#ifdef __ANDROID__
    bool load(AAssetManager* mgr, const char* param, const char* bin, int w, int h, bool useGpu, int threads);
#endif
    // rgba: RGBA8888, w x h, rowStride bytes; rotation: degrees cw to make upright (CameraX).
    std::vector<float> run(const unsigned char* rgba, int w, int h, int rowStride, int rotation);
    float lastInferMs() const { return lastMs_; }

private:
    ncnn::Net net_;
    int w_ = 384, h_ = 224;
    float lastMs_ = 0.f;
    std::vector<unsigned char> rotBuf_;
};
