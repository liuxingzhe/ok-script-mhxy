# 梦幻西游助手

启动脚本统一放在 `mhxy/` 下。`main_gui.py` 启动桌面界面，`main_background.py` 启动双机任务，`start_mcp.py` 启动开发服务。任务和预览页由 `config/mhxy_config.py` 注册。跑商逻辑在 `task/paoshang.py`，HDMI 预览页在 `ui/hdmi_preview.py`。

用 mhxy_ok 环境直接运行 `mhxy/main_gui.py` 打开界面。左侧 HDMI 预览默认使用采集卡 0。任务卡使用本机游戏窗口。

后台通过文件顶部的 `RUN_TASK` 选择任务，目前仅有 `paoshang`。新增任务时在 `mhxy/task/` 下创建包含 `Task` 类的模块，将模块名加入 `config/mhxy_config.py` 的 `TASKS`，GUI 和后台共用此列表。需要双机初始化时实现 `bind_hdmi(self, capture)`。

直接运行 `mhxy/main_background.py` 会打开实时监控，定位到游戏窗口后自动跑商。任务会向被控机发送真实输入，从长安出发领票、比价，经驿站到大唐国境。绿框标注 YOLO 目标，青圈标注游戏光标尖端，红十字显示最近 3 秒的移动目标。坐标相对游戏画面，关闭监视窗口请求停止任务。串口 RUN_PORT 本机为 COM3，家里为 COM4。采集卡索引 RUN_CAMERA 默认 0。

离线截图调试代码保留在 mhxy/tools/debug_hdmi.py。模型路径为 mhxy/assets/models/best.pt，换机时需单独复制。

离线回归：`& $py -m unittest discover -s mhxy/tests -p 'test_mhxy_*.py' -v`。所需依赖为 ok-script、一个 OpenCV 变体、pyserial、RapidOCR、ONNX Runtime、onnxocr-ppocrv6、Ultralytics 和匹配的 PyTorch/torchvision。当前环境使用 `opencv-python-headless`，不要同时安装 `opencv-python`。
