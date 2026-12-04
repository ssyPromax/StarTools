package com.startools.app;

import android.annotation.SuppressLint;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.util.Base64;
import android.view.Gravity;
import android.view.View;
import android.webkit.JavascriptInterface;
import android.webkit.URLUtil;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;

import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;

import java.io.BufferedInputStream;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

public class MainActivity extends AppCompatActivity {
    private static final String DATA_VERSION = "0.3.3";
    private WebView webView;
    private LinearLayout loadingOverlay;
    private TextView statusText;
    private ValueCallback<Uri[]> filePathCallback;
    private final ExecutorService executor = Executors.newFixedThreadPool(3);
    private AppUpdater appUpdater;
    private volatile String serverBaseUrl = "http://127.0.0.1:8766";

    private final ActivityResultLauncher<Intent> fileChooserLauncher =
            registerForActivityResult(new ActivityResultContracts.StartActivityForResult(), result -> {
                if (filePathCallback == null) return;
                Uri[] results = null;
                if (result.getResultCode() == RESULT_OK && result.getData() != null) {
                    Intent data = result.getData();
                    if (data.getClipData() != null) {
                        int count = data.getClipData().getItemCount();
                        results = new Uri[count];
                        for (int i = 0; i < count; i++) {
                            results[i] = data.getClipData().getItemAt(i).getUri();
                        }
                    } else if (data.getData() != null) {
                        results = new Uri[]{data.getData()};
                    }
                }
                filePathCallback.onReceiveValue(results);
                filePathCallback = null;
            });

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        appUpdater = new AppUpdater(this, executor);

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.parseColor("#0B1020"));

        webView = new WebView(this);
        webView.setBackgroundColor(Color.parseColor("#0B1020"));
        webView.setVisibility(View.INVISIBLE);

        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(true);
        settings.setBuiltInZoomControls(true);
        settings.setDisplayZoomControls(false);
        settings.setUseWideViewPort(true);
        settings.setLoadWithOverviewMode(true);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_ALWAYS_ALLOW);

        webView.addJavascriptInterface(new StarToolsBridge(), "StarToolsAndroid");

        webView.setWebViewClient(new WebViewClient() {
            @Override
            public void onPageFinished(WebView view, String url) {
                super.onPageFinished(view, url);
                loadingOverlay.setVisibility(View.GONE);
                webView.setVisibility(View.VISIBLE);
            }
        });

        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView webView,
                                             ValueCallback<Uri[]> callback,
                                             FileChooserParams params) {
                if (filePathCallback != null) {
                    filePathCallback.onReceiveValue(null);
                }
                filePathCallback = callback;
                Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType("*/*");
                intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                try {
                    fileChooserLauncher.launch(Intent.createChooser(intent, "选择星空图片"));
                } catch (Exception e) {
                    filePathCallback = null;
                    return false;
                }
                return true;
            }
        });

        webView.setDownloadListener((url, userAgent, contentDisposition, mimeType, contentLength) -> {
            String filename = URLUtil.guessFileName(url, contentDisposition, mimeType);
            downloadLocalFile(url, filename, mimeType);
        });

        loadingOverlay = new LinearLayout(this);
        loadingOverlay.setOrientation(LinearLayout.VERTICAL);
        loadingOverlay.setGravity(Gravity.CENTER);
        loadingOverlay.setBackgroundColor(Color.parseColor("#0B1020"));
        loadingOverlay.setPadding(48, 48, 48, 48);

        TextView title = new TextView(this);
        title.setText("StarTools");
        title.setTextSize(26);
        title.setTextColor(Color.parseColor("#E2E8F0"));
        title.setGravity(Gravity.CENTER);

        ProgressBar progressBar = new ProgressBar(this);
        LinearLayout.LayoutParams pbParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT);
        pbParams.topMargin = 36;
        pbParams.bottomMargin = 24;
        progressBar.setLayoutParams(pbParams);

        statusText = new TextView(this);
        statusText.setText("正在初始化环境...");
        statusText.setTextSize(14);
        statusText.setTextColor(Color.parseColor("#94A3B8"));
        statusText.setGravity(Gravity.CENTER);

        loadingOverlay.addView(title);
        loadingOverlay.addView(progressBar);
        loadingOverlay.addView(statusText);

        root.addView(webView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT));
        root.addView(loadingOverlay, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT));

        setContentView(root);
        startBackend();

        // Silent background update check shortly after launch
        new Handler(Looper.getMainLooper()).postDelayed(
                () -> appUpdater.checkForUpdate(false), 3000);
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (appUpdater != null) {
            appUpdater.onResume();
        }
    }

    private void updateStatus(String msg) {
        runOnUiThread(() -> statusText.setText(msg));
    }

    private void startBackend() {
        executor.execute(() -> {
            try {
                File dataDir = new File(getFilesDir(), "star_tools");
                File marker = new File(dataDir, ".version_" + DATA_VERSION);
                if (!marker.exists()) {
                    updateStatus("正在更新星表与界面资源...");
                    extractAssetsZip("star_tools_data.zip", dataDir);
                    //noinspection ResultOfMethodCallIgnored
                    marker.createNewFile();
                }

                updateStatus("正在启动本地服务...");
                if (!Python.isStarted()) {
                    Python.start(new AndroidPlatform(this));
                }
                Python py = Python.getInstance();
                PyObject entry = py.getModule("android_entry");
                int port = entry.callAttr("start_server", dataDir.getAbsolutePath(), 8766).toInt();

                serverBaseUrl = "http://127.0.0.1:" + port;
                final String targetUrl = serverBaseUrl + "/";
                runOnUiThread(() -> webView.loadUrl(targetUrl));
            } catch (Exception e) {
                e.printStackTrace();
                updateStatus("启动失败：" + e.getMessage());
            }
        });
    }

    private void extractAssetsZip(String assetName, File targetDir) throws Exception {
        if (!targetDir.exists() && !targetDir.mkdirs()) {
            throw new IllegalStateException("无法创建目录: " + targetDir);
        }
        String canonicalDest = targetDir.getCanonicalPath() + File.separator;
        byte[] buffer = new byte[65536];
        try (InputStream is = getAssets().open(assetName);
             ZipInputStream zis = new ZipInputStream(new BufferedInputStream(is))) {
            ZipEntry entry;
            while ((entry = zis.getNextEntry()) != null) {
                File outFile = new File(targetDir, entry.getName());
                if (!outFile.getCanonicalPath().startsWith(canonicalDest)) {
                    throw new SecurityException("非法压缩路径: " + entry.getName());
                }
                if (entry.isDirectory()) {
                    //noinspection ResultOfMethodCallIgnored
                    outFile.mkdirs();
                } else {
                    File parent = outFile.getParentFile();
                    if (parent != null && !parent.exists()) {
                        //noinspection ResultOfMethodCallIgnored
                        parent.mkdirs();
                    }
                    try (FileOutputStream fos = new FileOutputStream(outFile)) {
                        int len;
                        while ((len = zis.read(buffer)) > 0) {
                            fos.write(buffer, 0, len);
                        }
                    }
                }
                zis.closeEntry();
            }
        }
    }

    private void downloadLocalFile(String urlStr, String filename, String mimeType) {
        final String safeName = (filename == null || filename.trim().isEmpty())
                ? "startools_export"
                : filename.trim().replaceAll("[\\\\/:*?\"<>|]", "_");
        final String resolvedUrl = (urlStr != null && urlStr.startsWith("/"))
                ? (serverBaseUrl + urlStr)
                : urlStr;
        final String resolvedMime = (mimeType != null && !mimeType.isEmpty())
                ? mimeType
                : "application/octet-stream";

        executor.execute(() -> {
            try {
                if (resolvedUrl != null && resolvedUrl.startsWith("data:")) {
                    int commaIdx = resolvedUrl.indexOf(',');
                    if (commaIdx < 0) throw new IllegalArgumentException("无效数据链接");
                    byte[] bytes = Base64.decode(resolvedUrl.substring(commaIdx + 1), Base64.DEFAULT);
                    try (InputStream in = new ByteArrayInputStream(bytes)) {
                        saveStreamToDownloads(in, safeName, resolvedMime);
                    }
                } else {
                    HttpURLConnection conn = (HttpURLConnection) new URL(resolvedUrl).openConnection();
                    conn.setConnectTimeout(10000);
                    conn.setReadTimeout(30000);
                    try (InputStream in = conn.getInputStream()) {
                        saveStreamToDownloads(in, safeName, resolvedMime);
                    } finally {
                        conn.disconnect();
                    }
                }
                runOnUiThread(() -> Toast.makeText(
                        this, "已保存到下载目录/StarTools: " + safeName, Toast.LENGTH_LONG).show());
            } catch (Exception e) {
                runOnUiThread(() -> Toast.makeText(
                        this, "下载失败: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void saveStreamToDownloads(InputStream in, String filename, String mimeType) throws Exception {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ContentValues values = new ContentValues();
            values.put(MediaStore.Downloads.DISPLAY_NAME, filename);
            values.put(MediaStore.Downloads.MIME_TYPE, mimeType);
            values.put(MediaStore.Downloads.RELATIVE_PATH,
                    Environment.DIRECTORY_DOWNLOADS + "/StarTools");
            ContentResolver resolver = getContentResolver();
            Uri uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
            if (uri == null) {
                throw new IllegalStateException("无法创建下载文件");
            }
            try (OutputStream out = resolver.openOutputStream(uri)) {
                if (out == null) throw new IllegalStateException("无法写入下载文件");
                copyStream(in, out);
            }
        } else {
            File dir = new File(getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS), "StarTools");
            //noinspection ResultOfMethodCallIgnored
            dir.mkdirs();
            try (OutputStream out = new FileOutputStream(new File(dir, filename))) {
                copyStream(in, out);
            }
        }
    }

    private static void copyStream(InputStream in, OutputStream out) throws Exception {
        byte[] buf = new byte[16384];
        int n;
        while ((n = in.read(buf)) > 0) {
            out.write(buf, 0, n);
        }
    }

    private final class StarToolsBridge {
        @JavascriptInterface
        public void downloadFile(String url, String filename, String mimeType) {
            downloadLocalFile(url, filename, mimeType);
        }

        @JavascriptInterface
        public void checkUpdate() {
            if (appUpdater != null) {
                appUpdater.checkForUpdate(true);
            }
        }

        @JavascriptInterface
        public String getVersion() {
            return appUpdater != null ? appUpdater.getCurrentVersion() : BuildConfig.VERSION_NAME;
        }
    }

    @Override
    public void onBackPressed() {
        if (webView != null && webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onDestroy() {
        executor.shutdownNow();
        super.onDestroy();
    }
}
