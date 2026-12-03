# 项目报告配图

对应 `docs/项目报告.docx`。SVG 保留可编辑文字和矢量线条，PNG 为 3000 像素宽的 Word 兼容版本。

| 文件 | 报告位置 |
| --- | --- |
| 01-progress | 图1-1 项目进度 |
| 02-activity | 图2-1 分析、复核与导出活动 |
| 04-architecture | 图3-1 组件分层 |
| 05-classes | 图3-2 关键实现类依赖 |
| 06-crop | 图3-3 裁剪策略 |
| 07-frames | 图3-4 帧与连续片段 |
| 08-sequence | 图3-5 异步处理时序 |
| 09-state | 图3-6 预测任务状态 |
| 10-deployment | 图3-7 部署节点 |

依据：`apps/backend/server.py`、`services/task_service/`、`services/media/`、`services/model_adapter/`、`scripts/start_demo.py` 及 `docs/changes/`。采用关键路径概览，省略辅助方法和重复轮询消息；类图的虚线箭头表示使用依赖。真实界面截图保留原图，不以绘制的原型代替运行证据。

重绘：Windows 安装 Pillow 后执行 `python scripts/render_report_diagrams.py`。字体默认使用微软雅黑；脚本只生成图片，不自动改写 Word。报告的图号与目录已在 Word 中更新。后续修改图的比例时，应同步调整 Word 内图片尺寸并重新更新目录。

原图2-2用例图与功能列表重复，已移除；第2章后续界面图顺次重新编号。
