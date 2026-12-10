# ONNX Runtime encuentra sus clases y métodos por nombre desde JNI.
-keep class ai.onnxruntime.** { *; }

# ViewModelProvider usa este constructor mediante reflexión.
-keepclassmembers class pe.unmsm.braillescan.ScanModel {
    public <init>(android.app.Application);
}

-keepclassmembers,allowoptimization class pe.unmsm.braillescan.OfflineLanguages$Bridge {
    @android.webkit.JavascriptInterface <methods>;
}

# El sintetizador resuelve por JNI las clases de configuración y audio.
-keep class com.k2fsa.sherpa.onnx.** { *; }
-keep class pe.unmsm.braillescan.NativeOcr {
    public <init>(android.content.Context, int);
    public org.json.JSONObject request(java.lang.String, java.io.File);
}
-keep class pe.unmsm.braillescan.OfflineLanguages { *; }
-keep class pe.unmsm.braillescan.BundledSpeech { *; }
-keep class kotlin.Unit { *; }
