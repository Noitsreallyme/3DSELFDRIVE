// SDNet runtime: our detector's preprocessing + decoder, mirroring
// train/dataset.py (letterbox) and train/loss_decode.py (decode).
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "net.h"

#ifdef __ANDROID__
#include <android/asset_manager.h>
#endif

struct Detection {
    float x1, y1, x2, y2;  // pixels in the upright camera frame
    float score;
    int cls;
    // 3D heads (NaN when the model has none): observed yaw alpha (rad) and log(size / class prior) L, W, H
    float alpha = NAN, dl = NAN, dw = NAN, dh = NAN;
};

class SDNet {
public:
    // param/bin are NCNN files, imgsz/stride/nc come from sdnet.json.
#ifdef __ANDROID__
    bool load(AAssetManager* mgr, const char* param, const char* bin, int imgsz, int stride, int nc,
              bool useGpu, int threads);
#endif
    // From files (host-side tests).
    bool loadFiles(const char* param, const char* bin, int imgsz, int stride, int nc, int threads);
    // rgba: tightly packed RGBA8888, w x h, rowStride in bytes.
    // rotation: degrees clockwise needed to make the frame upright (CameraX rotationDegrees).
    std::vector<Detection> detect(const unsigned char* rgba, int w, int h, int rowStride, int rotation,
                                  float confThresh, int topK);
    float lastInferMs() const { return lastMs_; }
    bool usingGpu() const { return gpu_; }

private:
    ncnn::Net net_;
    int imgsz_ = 416, stride_ = 4, nc_ = 12;
    bool gpu_ = false;
    float lastMs_ = 0.f;
    std::vector<unsigned char> rotBuf_;
};
