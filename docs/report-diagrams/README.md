# 项目报告配图

对应 `docs/项目报告.docx`。报告中的 9 张绘制图已嵌入 SVG，保留矢量文字和线条；同时内置 PNG 回退图供不支持 SVG 的旧版阅读器显示。界面截图保留原始位图。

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

重绘：Windows 安装 Pillow 后执行 `python scripts/render_report_diagrams.py`。字体默认使用微软雅黑。随后安装 lxml 并执行 `python scripts/embed_report_svgs.py`，按图题将 SVG 和 PNG 回退图同步嵌入 Word。后续修改图的比例时，应同步调整 Word 内图片尺寸并重新更新目录。

原图2-2用例图与功能列表重复，已移除；第2章后续界面图顺次重新编号。

2026-12-04 配图以音乐教学范文为唯一风格参照：进度与模块结构图采用图1-2的深色主节点、蓝灰分支、彩色标记和弧线；流程、类、裁剪与部署图使用黑白工程线稿；时序图采用图2-4的淡黄表头、浅橙执行条和虚线返回。项目进度采用里程碑分支图，不称为甘特图。具体布局在 `scripts/report_reference_layouts.py`，内容仍依据本项目，不沿用范文中的业务实体。
