plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "io.imacheck.android"
    compileSdk = 35

    defaultConfig {
        applicationId = "io.imacheck.android"
        minSdk = 26
        targetSdk = 35
        val versionCodeProp = providers.gradleProperty("imacheckVersionCode").orNull?.toIntOrNull()
        val versionNameProp = providers.gradleProperty("imacheckVersionName").orNull?.takeIf { it.isNotBlank() }
        versionCode = versionCodeProp ?: 4
        versionName = versionNameProp ?: "2.0.0-beta.1"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        vectorDrawables {
            useSupportLibrary = true
        }
    }

    flavorDimensions += "distribution"
    productFlavors {
        create("direct") {
            dimension = "distribution"
            buildConfigField("boolean", "SUPPORTS_ACCESSIBILITY_CAPTURE", "true")
        }
        create("playStore") {
            dimension = "distribution"
            buildConfigField("boolean", "SUPPORTS_ACCESSIBILITY_CAPTURE", "false")
        }
    }

    signingConfigs {
        getByName("debug") {
            storeFile = file("imacheck-debug.keystore")
            storePassword = "android"
            keyAlias = "imacheckdebug"
            keyPassword = "android"
        }
        create("release") {
            val envPath = System.getenv("IMACHECK_RELEASE_KEYSTORE_PATH")?.takeIf { it.isNotBlank() }
            val envStorePw = System.getenv("IMACHECK_RELEASE_KEYSTORE_PASSWORD")?.takeIf { it.isNotBlank() }
            val envAlias = System.getenv("IMACHECK_RELEASE_KEY_ALIAS")?.takeIf { it.isNotBlank() }
            val envKeyPw = System.getenv("IMACHECK_RELEASE_KEY_PASSWORD")?.takeIf { it.isNotBlank() }
            val releaseFile = envPath?.let { file(it) }?.takeIf { it.exists() }
            if (releaseFile != null && envStorePw != null && envAlias != null && envKeyPw != null) {
                storeFile = releaseFile
                storePassword = envStorePw
                keyAlias = envAlias
                keyPassword = envKeyPw
            } else {
                storeFile = file("imacheck-debug.keystore")
                storePassword = "android"
                keyAlias = "imacheckdebug"
                keyPassword = "android"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            signingConfig = signingConfigs.getByName("release")
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug {
            signingConfig = signingConfigs.getByName("debug")
            applicationIdSuffix = ".debug"
            versionNameSuffix = "-debug"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    androidResources {
        noCompress += "onnx"
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.service)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.ui)
    implementation(libs.androidx.ui.graphics)
    implementation(libs.androidx.ui.tooling.preview)
    implementation(libs.androidx.material3)
    implementation(libs.androidx.material.icons.extended)
    implementation(libs.androidx.navigation.compose)

    // CameraX for live viewfinder, document/screen crop & perspective warp
    implementation(libs.androidx.camera.core)
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)
    implementation(libs.androidx.camera.view)

    // Provenance EXIF parsing & GPS/PII stripping
    implementation(libs.androidx.exifinterface)

    // On-device ONNX Runtime with NNAPI/QNN/GPU acceleration
    implementation(libs.onnxruntime.android)
    implementation(libs.kotlinx.coroutines.android)

    testImplementation(libs.junit)

    debugImplementation(libs.androidx.ui.tooling)
}
