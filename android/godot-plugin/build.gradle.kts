plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

// Godot 4 Android plugin (v2): exposes our perception pipeline to GDScript.
// Build: ./gradlew :perception:assembleRelease :godot-plugin:assembleRelease
// then run ../godot/tools/copy_plugin.sh to drop the AARs into the Godot project.
android {
    namespace = "dev.sdviz.godot"
    compileSdk = 35
    defaultConfig { minSdk = 26 }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    // Must match the Godot editor version used to export (Project > Export > Android, Gradle build).
    compileOnly("org.godotengine:godot:4.7.2.stable")
    implementation(project(":perception"))
}
