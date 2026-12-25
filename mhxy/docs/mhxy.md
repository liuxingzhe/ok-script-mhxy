# 梦幻西游助手

应用脚本集中在 mhxy 目录：`start_gui.py` 启动 GUI，`config/mhxy_config.py` 注册页面和任务，`task/paoshang.py` 是领票任务，`core/hdmi.py` 和 `core/ch9329.py` 封装采集与输入，`mhxy_hdmi.py` 提供双机命令行入口，`mhxy_hdmi_tab.py` 提供 GUI 预览页。独立的 `start_mcp.py` 只用于开发；框架的 `main.py` 和 `ok/` 不变。

从 `D:\projects\ok-script-mhxy` 打开 PowerShell。下面以本机已有的 Python 3.11 环境为例：

```powershell
$py = "C:\env\miniconda3\envs\mhxy_ok\python.exe"
& $py -m mhxy.start_gui
```

打开界面后选左侧 **HDMI 预览**，点 **读取一帧**，显示带 YOLO 识别框的画面。这一页不打开串口，也不会点击。「任务」里的领票卡仍使用本机窗口，不是双机入口。

也可以在 `D:\projects\ok-script-mhxy` 运行只读预览：

```powershell
& $py -m mhxy.mhxy_hdmi --image "D:\projects\mhxy\scripts\image\debug\paoshang_shots\win1_20261221_202655_421.png"
& $py -m mhxy.mhxy_hdmi
```

- 第一条读历史游戏截图（也可传含一个完整窗口的 HDMI 原帧），不打开 HDMI 或串口。第二条从 HDMI 取一张新帧，只识别不点击。两种方式均输出类别、置信度、位置，并覆盖写入 `logs/hdmi-preview.png`。
- 双机参数见 `mhxy/config/device.py`。本机 COM3，家里在启动前设置 `$env:MHXY_PORT = "COM4"`，波特率 9600。DirectShow 默认设备 0，可用 `MHXY_CAMERA` 指定索引。HDMI 全幅为 1920×1080，单窗口为 640×480。
- 模板放在 `mhxy/assets/templates`，模型放在 `mhxy/assets/models/best.pt`。模型目录由 Git 忽略，换机器时需要单独复制。
- 只支持一个完整、无遮挡的游戏窗口；多窗口或尺寸不匹配时不执行输入。正常 WGC/BitBlt 入口不变，双机入口不回退到 Windows 取图或输入。

先确认只读预览准确，再关闭旧版自动化，检查被控机画面、串口和游戏窗口。在被控机将人物停在长安帮派主管附近后，可显式运行 `& $py -m mhxy.mhxy_hdmi --receive`。**这条命令会发送真实点击**，Ctrl+C 停止后续动作；已发出的输入无法撤回。目前只接入领票点击，不包含跑商交易或完整导航。点击前用新帧复核窗口原点及验证码/战斗，但不把新帧号当作游戏已响应的证据。

离线回归：`& $py -m unittest discover -s mhxy/tests -p 'test_mhxy_*.py' -v`。所需依赖为 ok-script、一个 OpenCV 变体、pyserial、RapidOCR、ONNX Runtime、onnxocr-ppocrv6、Ultralytics 和匹配的 PyTorch/torchvision。当前环境使用 `opencv-python-headless`，不要同时安装 `opencv-python`。
