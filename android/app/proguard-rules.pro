# Keep Kotlin metadata & reflection attributes for Compose / Coroutines / Serialization
-keepattributes *Annotation*,Signature,InnerClasses,EnclosingMethod,RuntimeVisibleAnnotations,RuntimeInvisibleAnnotations
-keep class kotlin.Metadata { *; }
-keep class kotlinx.coroutines.** { *; }
-dontwarn kotlinx.coroutines.**

# ONNX Runtime JNI bindings (critical for release R8 minification)
-keep class ai.onnxruntime.** { *; }
-keepclassmembers class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# CameraX & Camera2 / Lifecycle bindings
-keep class androidx.camera.** { *; }
-keepclassmembers class androidx.camera.** { *; }
-dontwarn androidx.camera.**

# ImaCheck data models, network DTOs, and overlay / updater components
-keep class io.imacheck.android.model.** { *; }
-keep class io.imacheck.android.network.** { *; }
-keep class io.imacheck.android.updater.** { *; }
-keep class io.imacheck.android.overlay.** { *; }
-keep class io.imacheck.android.ml.DeepCheckClient$** { *; }
-keep class io.imacheck.android.ml.OnnxDetectorEngine$** { *; }

# Keep AndroidX ExifInterface & FileProvider
-keep class androidx.exifinterface.** { *; }
-keep class androidx.core.content.FileProvider { *; }
-dontwarn javax.annotation.**
-dontwarn org.codehaus.mojo.animal_sniffer.**
