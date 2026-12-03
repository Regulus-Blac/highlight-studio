# 2026-12-03 本机流程复验与 FFmpeg 导出兼容修复

本次从 main 拉取，检查起点为 `78c84b4`。统一启动入口使用独立的 `runtime/latest-check`，避免混入以前的任务。

## 发现与修复

本机最初没有可用的 FFmpeg/FFprobe。补齐工具后，FFmpeg 9.0.2 对 `-filter_script:v` 和 `-filter_complex_script` 返回 `Unrecognized option`，导致模拟分析成功但 MP4 导出失败。

渲染器现在读取并缓存 FFmpeg 的选项帮助：提供旧参数的版本继续使用原参数；已移除旧参数的版本使用 `-/filter:v` 和 `-/filter_complex`。滤镜仍通过文件传入，不引入 shell，也不会把长滤镜图放入命令行。新写法见 [FFmpeg 官方选项说明](https://ffmpeg.org/ffmpeg.html#Options)。

## 本次验证

- Windows、Python 3.13；FFmpeg 为 imageio-ffmpeg 0.8.2 包提供的 9.0.2；FFprobe 为 npm `@ffprobe-installer/win32-x64` 5.1.0 包的 2023-02-13 构建。本机临时探测工具较项目推荐的 6.1+ 旧，部署时仍按演示手册准备工具；这次结果只代表所列组合。
- `python -m unittest discover -s tests -v`：64 项，62 项通过、2 项跳过。跳过项为 Unix 可执行脚本的进程终止测试，以及当前 Windows 账户不支持的符号链接测试。日志保留在本机 `runtime/latest-tests.log`。
- `node --check apps/frontend/app.js`、`git diff --check` 通过。
- 浏览器实际上传 12 秒、640×360、25 fps、含音轨样片，选择 9:16 本机演示。分析返回两个片段；将第一段起点从 0 调为 0.4 秒，应用调整并打开裁剪预览。
- 拼接 MP4 自动下载：198×352、140 帧、5.6 秒，含音轨；单段 MP4 自动下载：198×352、65 帧、2.6 秒，含音轨。下载文件再次使用 FFprobe 检查。
- JSONL 自动下载成功；刷新网页后恢复原任务、0.4 秒起点及 5.6 秒选中总时长。

## 尚待验证

已有 GPU 主机的保存 SSH 端口拒绝连接，当前网页正确保持本机演示可用，并将云端处理置为未连接。本次没有重新执行真实模型推理，也没有更新远端代码。需要实例开机并确认当前 SSH 地址后，再同步代码、检查模型资产及执行真实分析和导出。历史 GPU 验收不计入本次通过项。
