plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "dev.sdviz.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.sdviz.app"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1-2d-proof"
        ndk { abiFilters += listOf("arm64-v8a") }
    }
    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug") // personal sideload build
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    androidResources { noCompress += listOf("bin", "param") }
    // Model files are shared with the Godot app: android/models/ (see README)
    sourceSets["main"].assets.srcDirs("src/main/assets", "../models")
}

dependencies {
    implementation(project(":perception"))
    implementation("androidx.camera:camera-view:1.4.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.core:core-ktx:1.15.0")
}
