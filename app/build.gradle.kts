plugins { id("com.android.application") }

android {
    namespace = "com.pixeldrive.agent"
    compileSdk = 37
    // F-Droid requires the APK signature block to omit Play dependency metadata.
    dependenciesInfo { includeInApk = false }
    defaultConfig {
        applicationId = "com.pixeldrive.agent"
        minSdk = 33
        targetSdk = 37
        versionCode = 20
        versionName = "0.2.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    sourceSets.named("main") {
        java.directories.add("../kernel/service/src")
        kotlin.directories.add("../kernel/service/src")
    }
    androidResources {
        // Model files are read through AssetManager file descriptors.
        noCompress += listOf("onnx", "model", "litertlm", "task", "bin", "tflite")
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    testOptions {
        unitTests.isReturnDefaultValues = true
    }
    val releaseStore = providers.environmentVariable("PIXELDRIVE_STORE").orNull
    if (releaseStore != null) {
        signingConfigs.create("prototype") {
            storeFile = file(releaseStore)
            storePassword = providers.environmentVariable("PIXELDRIVE_PASSWORD").get()
            keyAlias = "pixeldrive"
            keyPassword = storePassword
        }
    }
    buildTypes {
        release {
            if (releaseStore != null) signingConfig = signingConfigs.getByName("prototype")
        }
        debug { applicationIdSuffix = ".debug" }
    }
    packaging {
        resources.excludes += setOf("META-INF/*.kotlin_module")
        // Extract libLiteRtDispatch_GoogleTensor.so into nativeLibraryDir so
        // Backend.NPU(nativeLibraryDir = applicationInfo.nativeLibraryDir) loads it.
        jniLibs.useLegacyPackaging = true
    }
}

dependencies {
    implementation("androidx.activity:activity:1.13.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    implementation("androidx.work:work-runtime-ktx:2.12.0")
    // LiteRT-LM 0.20.1 uses LiteRT 2.4.1; pair it with the matching Google Tensor NPU runtime.
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.20.1")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-google-tensor:2.4.1")
    // sherpa-onnx: 6 MB keyword spotter for hands-free TikTok/Reels/Shorts control.
    implementation(files("libs/sherpa-onnx-2.0.4.aar"))
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250517")
    // Host JVM LiteRT-LM runtime for the real EmbeddingGemma semantic-shield tests.
    // 0.20.x JVM classes target Java 25; 0.19.1 has the same EmbeddingEngine API
    // and runs on the project's JDK 21 test JVM. Production Android uses 0.20.1.
    testImplementation("com.google.ai.edge.litertlm:litertlm-jvm:0.19.1")
}

configurations.configureEach {
    if (name == "testRuntimeClasspath") {
        exclude(group = "com.google.ai.edge.litertlm", module = "litertlm-android")
    }
}
