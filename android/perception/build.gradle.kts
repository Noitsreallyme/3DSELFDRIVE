plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

// Our perception core: camera -> SDNet (NCNN) -> tracker -> 3D lift -> SceneState.
// Shared by the 2D proof app (:app) and the Godot plugin (:godot-plugin).
android {
    namespace = "dev.sdviz.perception"
    compileSdk = 35
    ndkVersion = "29.0.14206865"  // r28+: the ncnn 20261020 prebuilt (glslang) needs it; same as Godot 4.7
    defaultConfig {
        minSdk = 26
        ndk { abiFilters += listOf("arm64-v8a") }
        externalNativeBuild { cmake { arguments += listOf("-DANDROID_STL=c++_static") } }
        consumerProguardFiles("consumer-rules.pro")
    }
    externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt"); version = "3.22.1" } }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    androidResources { noCompress += listOf("bin", "param", "onnx") }
    // The trained model (sdnet-int8.ncnn.param/.bin + sdnet.json) lives in android/models/
    // and is packaged into this library, so both the debug app and the Godot app get it.
    sourceSets["main"].assets.srcDirs("../models")
}

dependencies {
    val camerax = "1.4.1"
    api("androidx.camera:camera-core:$camerax")
    api("androidx.camera:camera-camera2:$camerax")
    api("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.core:core-ktx:1.15.0")
    // comma.ai openpilot driving model (optional asset op_driving.onnx) runs on ONNX Runtime
    api("com.microsoft.onnxruntime:onnxruntime-android:1.28.0")
}
