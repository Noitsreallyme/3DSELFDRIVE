#include <android/asset_manager_jni.h>
#include <jni.h>

#include <memory>
#include <mutex>

#include "gpu.h"
#include "sdlane.h"
#include "sdnet.h"

static std::unique_ptr<SDNet> g_net;
static std::mutex g_lock;
static std::unique_ptr<SDLane> g_lane;
static std::mutex g_lane_lock;

extern "C" {

JNIEXPORT jint JNI_OnLoad(JavaVM*, void*) {
    ncnn::create_gpu_instance();
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNI_OnUnload(JavaVM*, void*) {
    std::lock_guard<std::mutex> l(g_lock);
    g_net.reset();
    {
        std::lock_guard<std::mutex> l2(g_lane_lock);
        g_lane.reset();
    }
    ncnn::destroy_gpu_instance();
}

JNIEXPORT jboolean JNICALL Java_dev_sdviz_perception_Detector_nativeLoad(JNIEnv* env, jobject, jobject assets, jstring param,
                                                                   jstring bin, jint imgsz, jint stride, jint nc,
                                                                   jboolean gpu, jint threads) {
    AAssetManager* mgr = AAssetManager_fromJava(env, assets);
    const char* p = env->GetStringUTFChars(param, nullptr);
    const char* b = env->GetStringUTFChars(bin, nullptr);
    std::lock_guard<std::mutex> l(g_lock);
    g_net = std::make_unique<SDNet>();
    bool ok = g_net->load(mgr, p, b, imgsz, stride, nc, gpu, threads);
    env->ReleaseStringUTFChars(param, p);
    env->ReleaseStringUTFChars(bin, b);
    if (!ok) g_net.reset();
    return ok;
}

// Returns a flat float array: [inferMs, gpu, n, (x1,y1,x2,y2,score,cls,alpha,dl,dw,dh) * n] (3D NaN if none)
JNIEXPORT jfloatArray JNICALL Java_dev_sdviz_perception_Detector_nativeDetect(JNIEnv* env, jobject, jobject rgbaBuffer,
                                                                         jint w, jint h, jint rowStride,
                                                                         jint rotation, jfloat conf, jint topK) {
    std::lock_guard<std::mutex> l(g_lock);
    if (!g_net) return env->NewFloatArray(0);
    auto* px = static_cast<unsigned char*>(env->GetDirectBufferAddress(rgbaBuffer));
    if (!px) return env->NewFloatArray(0);
    auto dets = g_net->detect(px, w, h, rowStride, rotation, conf, topK);
    const int n = (int)dets.size();
    std::vector<float> flat(3 + 10 * n);
    flat[0] = g_net->lastInferMs();
    flat[1] = g_net->usingGpu() ? 1.f : 0.f;
    flat[2] = (float)n;
    for (int i = 0; i < n; ++i) {
        float* o = &flat[3 + 10 * i];
        o[0] = dets[i].x1; o[1] = dets[i].y1; o[2] = dets[i].x2; o[3] = dets[i].y2;
        o[4] = dets[i].score; o[5] = (float)dets[i].cls;
        o[6] = dets[i].alpha; o[7] = dets[i].dl; o[8] = dets[i].dw; o[9] = dets[i].dh;
    }
    jfloatArray arr = env->NewFloatArray((jsize)flat.size());
    env->SetFloatArrayRegion(arr, 0, (jsize)flat.size(), flat.data());
    return arr;
}

JNIEXPORT jboolean JNICALL Java_dev_sdviz_perception_LaneDetector_nativeLoad(JNIEnv* env, jobject, jobject assets,
                                                                        jstring param, jstring bin, jint w, jint h,
                                                                        jboolean gpu, jint threads) {
    AAssetManager* mgr = AAssetManager_fromJava(env, assets);
    const char* p = env->GetStringUTFChars(param, nullptr);
    const char* b = env->GetStringUTFChars(bin, nullptr);
    std::lock_guard<std::mutex> l(g_lane_lock);
    g_lane = std::make_unique<SDLane>();
    bool ok = g_lane->load(mgr, p, b, w, h, gpu, threads);
    env->ReleaseStringUTFChars(param, p);
    env->ReleaseStringUTFChars(bin, b);
    if (!ok) g_lane.reset();
    return ok;
}

// Returns [inferMs, out0...] (softmaxed lane probabilities, layout in sdlane.json), or empty on error.
JNIEXPORT jfloatArray JNICALL Java_dev_sdviz_perception_LaneDetector_nativeRun(JNIEnv* env, jobject, jobject rgbaBuffer,
                                                                         jint w, jint h, jint rowStride, jint rotation) {
    std::lock_guard<std::mutex> l(g_lane_lock);
    if (!g_lane) return env->NewFloatArray(0);
    auto* px = static_cast<unsigned char*>(env->GetDirectBufferAddress(rgbaBuffer));
    if (!px) return env->NewFloatArray(0);
    std::vector<float> v = g_lane->run(px, w, h, rowStride, rotation);
    v.insert(v.begin(), g_lane->lastInferMs());
    jfloatArray arr = env->NewFloatArray((jsize)v.size());
    env->SetFloatArrayRegion(arr, 0, (jsize)v.size(), v.data());
    return arr;
}

}  // extern "C"
