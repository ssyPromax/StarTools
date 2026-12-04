package com.startools.app;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.Settings;
import android.widget.Toast;

import androidx.appcompat.app.AlertDialog;
import androidx.core.content.FileProvider;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Checks GitHub Releases in the background without hitting unauthenticated API rate limits
 * (uses web /releases/latest redirect + expanded_assets first, with API fallback),
 * silently downloads newer APK releases, and prompts the user to install once ready.
 */
public class AppUpdater {
    private static final String REPO_PATH = "ssyPromax/StarTools";
    private static final String LATEST_RELEASE_WEB =
            "https://github.com/" + REPO_PATH + "/releases/latest";
    private static final String EXPANDED_ASSETS_PREFIX =
            "https://github.com/" + REPO_PATH + "/releases/expanded_assets/";
    private static final String LATEST_RELEASE_API =
            "https://api.github.com/repos/" + REPO_PATH + "/releases/latest";
    private static final String USER_AGENT =
            "Mozilla/5.0 (Linux; Android 14; Mobile) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36";

    private static final Pattern APK_HREF_PATTERN =
            Pattern.compile("href=\"(/" + REPO_PATH + "/releases/download/[^\"]+\\.apk)\"");

    private final Activity activity;
    private final ExecutorService executor;
    private final AtomicBoolean checking = new AtomicBoolean(false);
    private File pendingInstallApk;

    public AppUpdater(Activity activity, ExecutorService executor) {
        this.activity = activity;
        this.executor = executor;
    }

    public String getCurrentVersion() {
        return BuildConfig.VERSION_NAME;
    }

    public void checkForUpdate(boolean manual) {
        if (!checking.compareAndSet(false, true)) {
            if (manual) {
                toast("正在检查更新，请稍候…");
            }
            return;
        }
        if (manual) {
            toast("正在检查新版本…");
        }
        executor.execute(() -> {
            try {
                ReleaseInfo latest = fetchLatestRelease();
                if (latest == null || latest.apkUrl == null) {
                    if (manual) toast("未找到可下载的更新包");
                    return;
                }
                if (!isNewerVersion(latest.version, getCurrentVersion())) {
                    if (manual) toast("当前已是最新版本 (v" + getCurrentVersion() + ")");
                    return;
                }

                if (manual) {
                    toast("发现新版本 v" + latest.version + "，正在后台下载…");
                }
                File apkFile = downloadApkInBackground(latest);
                if (apkFile != null && apkFile.isFile()) {
                    activity.runOnUiThread(() -> showInstallPrompt(latest, apkFile));
                }
            } catch (Exception e) {
                if (manual) {
                    toast("检查更新失败：" + e.getMessage());
                }
            } finally {
                checking.set(false);
            }
        });
    }

    public void onResume() {
        if (pendingInstallApk != null && pendingInstallApk.isFile()) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O
                    || activity.getPackageManager().canRequestPackageInstalls()) {
                File apk = pendingInstallApk;
                pendingInstallApk = null;
                launchApkInstaller(apk);
            }
        }
    }

    private ReleaseInfo fetchLatestRelease() throws Exception {
        try {
            ReleaseInfo viaWeb = fetchLatestReleaseViaWeb();
            if (viaWeb != null && viaWeb.apkUrl != null) {
                return viaWeb;
            }
        } catch (Exception ignored) {
            // Fall through to GitHub REST API fallback
        }
        return fetchLatestReleaseViaApi();
    }

    /**
     * Uses GitHub's public /releases/latest 302 redirect and /releases/expanded_assets/<tag>
     * which are not subject to the 60 req/hr unauthenticated api.github.com IP rate limit (HTTP 403).
     */
    private ReleaseInfo fetchLatestReleaseViaWeb() throws Exception {
        HttpURLConnection conn = (HttpURLConnection) new URL(LATEST_RELEASE_WEB).openConnection();
        conn.setRequestMethod("GET");
        conn.setInstanceFollowRedirects(false);
        conn.setConnectTimeout(10000);
        conn.setReadTimeout(15000);
        conn.setRequestProperty("User-Agent", USER_AGENT);

        int code = conn.getResponseCode();
        String location = conn.getHeaderField("Location");
        conn.disconnect();

        if ((code != HttpURLConnection.HTTP_MOVED_TEMP
                && code != HttpURLConnection.HTTP_MOVED_PERM
                && code != HttpURLConnection.HTTP_SEE_OTHER
                && code != 307 && code != 308)
                || location == null || !location.contains("/releases/tag/")) {
            throw new IllegalStateException("HTTP " + code);
        }

        int idx = location.lastIndexOf("/releases/tag/");
        String tagName = location.substring(idx + "/releases/tag/".length()).trim();
        int qIdx = tagName.indexOf('?');
        if (qIdx >= 0) tagName = tagName.substring(0, qIdx);
        String version = normalizeVersion(tagName);
        if (version.isEmpty()) return null;

        String apkUrl = findApkUrlInExpandedAssets(tagName);
        if (apkUrl == null) {
            apkUrl = "https://github.com/" + REPO_PATH
                    + "/releases/download/" + tagName
                    + "/StarTools-" + tagName + "-arm64.apk";
        }
        return new ReleaseInfo(version, "", apkUrl, -1);
    }

    private String findApkUrlInExpandedAssets(String tagName) {
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL(EXPANDED_ASSETS_PREFIX + tagName).openConnection();
            conn.setRequestMethod("GET");
            conn.setConnectTimeout(10000);
            conn.setReadTimeout(15000);
            conn.setRequestProperty("User-Agent", USER_AGENT);
            if (conn.getResponseCode() != HttpURLConnection.HTTP_OK) {
                return null;
            }
            StringBuilder sb = new StringBuilder();
            try (BufferedReader reader = new BufferedReader(
                    new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = reader.readLine()) != null) {
                    sb.append(line).append('\n');
                }
            }
            Matcher m = APK_HREF_PATTERN.matcher(sb.toString());
            if (m.find()) {
                return "https://github.com" + m.group(1);
            }
        } catch (Exception ignored) {
            // Fallback to conventional asset name
        } finally {
            if (conn != null) conn.disconnect();
        }
        return null;
    }

    private ReleaseInfo fetchLatestReleaseViaApi() throws Exception {
        HttpURLConnection conn = (HttpURLConnection) new URL(LATEST_RELEASE_API).openConnection();
        conn.setRequestMethod("GET");
        conn.setConnectTimeout(10000);
        conn.setReadTimeout(15000);
        conn.setRequestProperty("Accept", "application/vnd.github+json");
        conn.setRequestProperty("User-Agent", "StarTools-Android/" + getCurrentVersion());

        int code = conn.getResponseCode();
        if (code != HttpURLConnection.HTTP_OK) {
            conn.disconnect();
            throw new IllegalStateException("HTTP " + code);
        }

        StringBuilder sb = new StringBuilder();
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                sb.append(line);
            }
        } finally {
            conn.disconnect();
        }

        JSONObject root = new JSONObject(sb.toString());
        String tagName = root.optString("tag_name", "").trim();
        String version = normalizeVersion(tagName);
        String body = root.optString("body", "").trim();
        String apkUrl = null;
        long apkSize = -1;

        JSONArray assets = root.optJSONArray("assets");
        if (assets != null) {
            for (int i = 0; i < assets.length(); i++) {
                JSONObject asset = assets.optJSONObject(i);
                if (asset == null) continue;
                String name = asset.optString("name", "");
                if (name.toLowerCase().endsWith(".apk")) {
                    apkUrl = asset.optString("browser_download_url", null);
                    apkSize = asset.optLong("size", -1);
                    break;
                }
            }
        }
        if (version.isEmpty()) return null;
        return new ReleaseInfo(version, body, apkUrl, apkSize);
    }

    private File downloadApkInBackground(ReleaseInfo release) throws Exception {
        File baseDir = activity.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS);
        File updatesDir = new File(baseDir != null ? baseDir : activity.getCacheDir(), "updates");
        if (!updatesDir.exists() && !updatesDir.mkdirs()) {
            throw new IllegalStateException("无法创建更新目录");
        }

        String safeVer = release.version.replaceAll("[^0-9A-Za-z._-]", "_");
        File target = new File(updatesDir, "StarTools-" + safeVer + ".apk");
        if (target.isFile() && release.apkSize > 0 && target.length() == release.apkSize) {
            return target;
        }

        File temp = new File(updatesDir, "StarTools-" + safeVer + ".apk.part");
        HttpURLConnection conn = openFollowingRedirects(release.apkUrl, 5);
        long expectedLen = conn.getContentLengthLong();
        if (target.isFile() && expectedLen > 0 && target.length() == expectedLen) {
            conn.disconnect();
            return target;
        }

        try (InputStream in = new BufferedInputStream(conn.getInputStream());
             FileOutputStream out = new FileOutputStream(temp)) {
            byte[] buffer = new byte[32768];
            int len;
            while ((len = in.read(buffer)) > 0) {
                out.write(buffer, 0, len);
            }
        } finally {
            conn.disconnect();
        }

        if (target.exists()) {
            //noinspection ResultOfMethodCallIgnored
            target.delete();
        }
        if (!temp.renameTo(target)) {
            throw new IllegalStateException("保存更新包失败");
        }
        return target;
    }

    private HttpURLConnection openFollowingRedirects(String urlStr, int maxRedirects) throws Exception {
        String current = urlStr;
        for (int i = 0; i < maxRedirects; i++) {
            HttpURLConnection conn = (HttpURLConnection) new URL(current).openConnection();
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(15000);
            conn.setReadTimeout(60000);
            conn.setRequestProperty("User-Agent", USER_AGENT);
            int code = conn.getResponseCode();
            if (code == HttpURLConnection.HTTP_MOVED_TEMP
                    || code == HttpURLConnection.HTTP_MOVED_PERM
                    || code == HttpURLConnection.HTTP_SEE_OTHER
                    || code == 307 || code == 308) {
                String location = conn.getHeaderField("Location");
                conn.disconnect();
                if (location == null || location.isEmpty()) {
                    throw new IllegalStateException("重定向地址为空");
                }
                current = location;
                continue;
            }
            if (code != HttpURLConnection.HTTP_OK) {
                conn.disconnect();
                throw new IllegalStateException("下载失败 HTTP " + code);
            }
            return conn;
        }
        throw new IllegalStateException("重定向次数过多");
    }

    private void showInstallPrompt(ReleaseInfo release, File apkFile) {
        if (activity.isFinishing() || activity.isDestroyed()) return;
        String notes = release.notes.isEmpty()
                ? "新版本 v" + release.version + " 已在后台下载完成，是否立即安装？"
                : "新版本已在后台下载完成：\n\n" + release.notes;
        new AlertDialog.Builder(activity)
                .setTitle("发现新版本 v" + release.version)
                .setMessage(notes)
                .setPositiveButton("立即安装", (dialog, which) -> installApk(apkFile))
                .setNegativeButton("稍后再说", null)
                .show();
    }

    private void installApk(File apkFile) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
                && !activity.getPackageManager().canRequestPackageInstalls()) {
            pendingInstallApk = apkFile;
            toast("请先开启“允许安装未知来源应用”权限");
            Intent settingsIntent = new Intent(
                    Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                    Uri.parse("package:" + activity.getPackageName()));
            activity.startActivity(settingsIntent);
            return;
        }
        launchApkInstaller(apkFile);
    }

    private void launchApkInstaller(File apkFile) {
        try {
            Uri apkUri = FileProvider.getUriForFile(
                    activity,
                    activity.getPackageName() + ".fileprovider",
                    apkFile);
            Intent intent = new Intent(Intent.ACTION_VIEW);
            intent.setDataAndType(apkUri, "application/vnd.android.package-archive");
            intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            activity.startActivity(intent);
        } catch (Exception e) {
            toast("无法调起安装器：" + e.getMessage());
        }
    }

    private void toast(String message) {
        activity.runOnUiThread(() -> Toast.makeText(activity, message, Toast.LENGTH_LONG).show());
    }

    static String normalizeVersion(String raw) {
        if (raw == null) return "";
        String cleaned = raw.trim();
        if (cleaned.startsWith("v") || cleaned.startsWith("V")) {
            cleaned = cleaned.substring(1);
        }
        return cleaned.trim();
    }

    static boolean isNewerVersion(String remote, String local) {
        String[] rParts = normalizeVersion(remote).split("[^0-9]+");
        String[] lParts = normalizeVersion(local).split("[^0-9]+");
        int maxLen = Math.max(rParts.length, lParts.length);
        for (int i = 0; i < maxLen; i++) {
            int r = (i < rParts.length && !rParts[i].isEmpty()) ? Integer.parseInt(rParts[i]) : 0;
            int l = (i < lParts.length && !lParts[i].isEmpty()) ? Integer.parseInt(lParts[i]) : 0;
            if (r > l) return true;
            if (r < l) return false;
        }
        return false;
    }

    private static final class ReleaseInfo {
        final String version;
        final String notes;
        final String apkUrl;
        final long apkSize;

        ReleaseInfo(String version, String notes, String apkUrl, long apkSize) {
            this.version = version;
            this.notes = notes;
            this.apkUrl = apkUrl;
            this.apkSize = apkSize;
        }
    }
}
