# 梦幻西游助手

应用脚本集中在 mhxy 目录：`start_gui.py` 启动 GUI，`mhxy_config.py` 注册页面和任务，`mhxy_receive.py` 是领票任务，`mhxy_hdmi.py` 和 `mhxy_hdmi_tab.py` 负责双机接入与预览。独立的 `start_mcp.py` 只用于开发；框架的 `main.py` 和 `ok/` 不变。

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
- 旧版项目默认使用相邻目录 `D:\projects\mhxy`。若不在此处，可设置 `$env:MHXY_LEGACY_ROOT = "D:\实际目录\mhxy"`。继续使用旧版的采集卡、串口、分辨率、模板和 `assets/models/best.pt`，不复制配置。
- 只支持一个完整、无遮挡的游戏窗口；多窗口或尺寸不匹配时不执行输入。正常 WGC/BitBlt 入口不变，双机入口不回退到 Windows 取图或输入。

先确认只读预览准确，再关闭旧版自动化，检查被控机画面、串口和游戏窗口。在被控机将人物停在长安帮派主管附近后，可显式运行 `& $py -m mhxy.mhxy_hdmi --receive`。**这条命令会发送真实点击**，Ctrl+C 停止后续动作；已发出的输入无法撤回。目前只接入领票点击，不包含跑商交易或完整导航。点击前用新帧复核窗口原点及验证码/战斗，但不把新帧号当作游戏已响应的证据。

离线回归：`& $py -m unittest discover -s tests -p 'test_mhxy_*.py' -v`。所需依赖为 ok-script、一个 OpenCV 变体、pyserial、RapidOCR、ONNX Runtime、onnxocr-ppocrv6、Ultralytics 和匹配的 PyTorch/torchvision。当前环境使用 `opencv-python-headless`，不要同时安装 `opencv-python`。
