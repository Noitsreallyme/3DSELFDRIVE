// Warp a phone camera frame (RGBA, any CameraX rotation) into comma.ai's model frame, packed the
// way openpilot's driving model expects one camera image: YUV420 at 512x256, as 6 planes of
// 128x256 (Y even/even, Y odd/even, Y even/odd, Y odd/odd, U, V). Nearest-neighbour sampling with
// clamped coordinates, like openpilot's own warp (tinygrad examples/openpilot/compile_warp.py).
#include <jni.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

struct Src {
    const uint8_t* px;
    int w, h, stride, rot;  // raw buffer; rot = degrees cw that make it upright
    int uw, uh;             // upright size
    inline const uint8_t* at(int ux, int uy) const {
        ux = std::min(std::max(ux, 0), uw - 1);
        uy = std::min(std::max(uy, 0), uh - 1);
        int rx, ry;
        switch (rot) {
            case 90: rx = uy; ry = h - 1 - ux; break;
            case 180: rx = w - 1 - ux; ry = h - 1 - uy; break;
            case 270: rx = w - 1 - uy; ry = ux; break;
            default: rx = ux; ry = uy;
        }
        return px + (size_t)ry * stride + (size_t)rx * 4;
    }
};

inline uint8_t clamp8(float v) { return (uint8_t)std::min(255.f, std::max(0.f, v + 0.5f)); }

}  // namespace

extern "C" JNIEXPORT void JNICALL Java_dev_sdviz_perception_OpenpilotModel_nativeWarp(
    JNIEnv* env, jobject, jobject rgbaBuf, jint w, jint h, jint rowStride, jint rotation, jfloatArray mArr,
    jobject outBuf, jint outOffset) {
    auto* px = static_cast<const uint8_t*>(env->GetDirectBufferAddress(rgbaBuf));
    auto* out = static_cast<uint8_t*>(env->GetDirectBufferAddress(outBuf));
    if (!px || !out) return;
    float M[9];
    env->GetFloatArrayRegion(mArr, 0, 9, M);  // model pixel -> upright camera pixel (homography)
    Src s{px, w, h, rowStride, ((rotation % 360) + 360) % 360, 0, 0};
    s.uw = (s.rot == 90 || s.rot == 270) ? h : w;
    s.uh = (s.rot == 90 || s.rot == 270) ? w : h;
    const int W = 512, H = 256, PW = W / 2, PH = H / 2;  // planes are 128 x 256
    uint8_t* o = out + outOffset;
    auto sample = [&](float x, float y, float& r, float& g, float& b) {
        const float sx = M[0] * x + M[1] * y + M[2];
        const float sy = M[3] * x + M[4] * y + M[5];
        const float sw = M[6] * x + M[7] * y + M[8];
        const uint8_t* p = s.at((int)std::lround(sx / sw), (int)std::lround(sy / sw));
        r = p[0]; g = p[1]; b = p[2];
    };
    // BT.601 limited range (what camera ISPs put in NV12)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float r, g, b;
            sample((float)x, (float)y, r, g, b);
            const uint8_t Y = clamp8(16.f + (65.481f * r + 128.553f * g + 24.966f * b) / 255.f);
            const int plane = (y & 1) + 2 * (x & 1);  // 0: even/even, 1: odd row, 2: odd col, 3: both
            o[(size_t)plane * PH * PW + (size_t)(y >> 1) * PW + (x >> 1)] = Y;
        }
    }
    for (int y = 0; y < PH; ++y) {
        for (int x = 0; x < PW; ++x) {
            float r, g, b;
            sample(2.f * x, 2.f * y, r, g, b);
            o[(size_t)4 * PH * PW + (size_t)y * PW + x] = clamp8(128.f + (-37.797f * r - 74.203f * g + 112.f * b) / 255.f);
            o[(size_t)5 * PH * PW + (size_t)y * PW + x] = clamp8(128.f + (112.f * r - 93.786f * g - 18.214f * b) / 255.f);
        }
    }
}
