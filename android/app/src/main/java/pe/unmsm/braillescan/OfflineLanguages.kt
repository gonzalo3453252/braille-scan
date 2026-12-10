package pe.unmsm.braillescan

import android.annotation.SuppressLint
import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.webkit.JavascriptInterface
import android.webkit.RenderProcessGoneDetail
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import org.json.JSONArray
import java.io.ByteArrayInputStream

/** Serves the packaged language engines from a local origin. */
@SuppressLint("SetJavaScriptEnabled")
internal class OfflineLanguages(context: Context) {
    private companion object {
        const val HOST = "appassets.androidplatform.net"
        const val ROOT = "/offline/"
        const val START_PAGE = "https://$HOST${ROOT}index.html"
        val ASSET_PATH = Regex("[A-Za-z0-9_./-]+")
    }

    private val main = Handler(Looper.getMainLooper())
    private val assets = context.assets
    private var serial = 0
    private var ready = false
    var closed = false
        private set
    private val queued = mutableMapOf<Int, String>()
    private val translations = mutableMapOf<Int, (String?) -> Unit>()

    private val web = WebView(context).apply {
        settings.javaScriptEnabled = true
        settings.allowFileAccess = false
        settings.allowContentAccess = false
        addJavascriptInterface(Bridge(), "AndroidOffline")
        webViewClient = object : WebViewClient() {
            override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest) = true

            override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse =
                serveAsset(request.url)

            override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
                if (request.isForMainFrame) fail()
            }

            override fun onRenderProcessGone(view: WebView, detail: RenderProcessGoneDetail): Boolean {
                fail()
                return true
            }
        }
    }

    init {
        web.loadUrl(START_PAGE)
        main.postDelayed({ if (!ready) fail() }, 25_000)
    }

    private fun serveAsset(uri: Uri): WebResourceResponse {
        val path = uri.path.orEmpty()
        if (uri.scheme == "https" && uri.host == HOST && path.startsWith(ROOT) &&
            ASSET_PATH.matches(path) && path.split('/').none { it == "." || it == ".." }) {
            val extension = path.substringAfterLast('.')
            val mime = when (extension) {
                "html" -> "text/html"
                "js" -> "text/javascript"
                "json" -> "application/json"
                "wasm" -> "application/wasm"
                else -> "application/octet-stream"
            }
            val encoding = if (extension in setOf("html", "js", "json")) "UTF-8" else null
            val input = runCatching { assets.open(path.removePrefix("/")) }.getOrNull()
            if (input != null) return WebResourceResponse(mime, encoding, input)
        }
        return WebResourceResponse("text/plain", "UTF-8", 404, "Not Found", emptyMap(),
            ByteArrayInputStream(byteArrayOf()))
    }

    private inner class Bridge {
        @JavascriptInterface fun ready() {
            main.post {
                if (closed) return@post
                ready = true
                queued.values.forEach(::evaluate)
                queued.clear()
            }
        }

        @JavascriptInterface fun translated(id: Int, ok: Boolean, result: String) {
            main.post { translations.remove(id)?.invoke(result.takeIf { ok }) }
        }

    }

    fun translate(from: String, to: String, text: String, onDone: (String?) -> Unit): Int {
        val id = ++serial
        translations[id] = onDone
        enqueue(id, "translate", from, to, text)
        main.postDelayed({
            val pending = translations[id] ?: return@postDelayed
            cancelTranslation(id)
            pending(null)
        }, 120_000)
        return id
    }

    fun cancelTranslation(id: Int) {
        translations.remove(id)
        cancel(id, "stopTranslation")
    }

    private fun enqueue(id: Int, method: String, vararg values: Any) {
        val args = JSONArray().put(id)
        values.forEach { args.put(it) }
        val call = "window.offline.$method(...$args)"
        if (ready) evaluate(call) else queued[id] = call
    }

    private fun cancel(id: Int, method: String) {
        queued.remove(id)
        if (ready && !closed) evaluate("window.offline.$method($id)")
    }

    private fun evaluate(script: String) = web.evaluateJavascript(script, null)

    private fun fail() {
        if (closed) return
        val onTranslateError = translations.values.toList()
        close()
        onTranslateError.forEach { it(null) }
    }

    fun close() {
        if (closed) return
        closed = true
        main.removeCallbacksAndMessages(null)
        queued.clear()
        translations.clear()
        web.removeJavascriptInterface("AndroidOffline")
        web.destroy()
    }
}
