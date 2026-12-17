plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}
android {
    namespace = "pe.unmsm.braillescan"
    compileSdk = 35
    defaultConfig {
        applicationId = "pe.unmsm.braillescan.experiment191"
        minSdk = 28
        targetSdk = 34
        versionCode = 13
        versionName = "1.9.1-lab"
        testInstrumentationRunner = "pe.unmsm.braillescan.OcrBenchmark"
        ndk { abiFilters += listOf("arm64-v8a", "x86_64") }
    }
    signingConfigs.getByName("debug") {
        System.getenv("ANDROID_USER_HOME")?.let { home ->
            val key = file("$home/debug.keystore")
            if (key.isFile) storeFile = key
        }
    }
    buildTypes {
        release {
            // Firmar la revisión de prueba con la misma clave que la APK 1.2.
            signingConfig = signingConfigs.getByName("debug")
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
    testBuildType = "release"
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    packaging {
        jniLibs.useLegacyPackaging = true
        jniLibs.excludes += "**/x86/**"
    }
}
chaquopy {
    defaultConfig {
        version = "3.10"
        System.getenv("BRAILLE_BUILD_PYTHON")?.let { buildPython(it) }
        pip {
            install("numpy<2")
            install("scipy==1.8.1")
            install("opencv-python-headless==4.5.1.48")
            install("Pillow>=9.1,<12")
        }
    }
}
dependencies {
    implementation(files("libs/sherpa-onnx-static-1.12.40.aar"))
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.core:core-ktx:1.13.0")
    implementation("androidx.lifecycle:lifecycle-livedata-core:2.8.7")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.21.0")
}
