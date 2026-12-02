# StarTools Android Project (v0.2)

基于原版 `star_tools`（Python + Web）使用 Android WebView + Chaquopy 打包的完整 Android Studio 工程，包含去云增强版 `star_detector.py`。

## 目录说明
- `app/src/main/java/com/startools/app/MainActivity.java`：原生 WebView 容器、首次启动解压星表、本地图片选择与文件下载支持
- `app/src/main/python/`：服务端与检测算法源码（含去云优化版 `star_detector.py`、`android_entry.py`）
- `app/src/main/assets/star_tools_data.zip`：完整 Tycho-2 星表、中文星名、星座连线、IAU 星座边界数据与前端 `web/` 页面

## 编译方式
1. 使用 Android Studio 打开本项目（需 JDK 17、Android SDK 34、本机已安装 Python 3.11）。
2. 如需指定本机 Python 路径，可在 `app/build.gradle` 的 `chaquopy.defaultConfig` 中取消注释或添加 `buildPython`。
3. 点击 **Build -> Build APK(s)** 或在命令行运行 `./gradlew assembleDebug`（或 `gradle assembleDebug`）。
