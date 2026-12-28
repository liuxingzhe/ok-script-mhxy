# 梦幻西游助手

启动脚本统一放在 `mhxy/` 下。`main_gui.py` 启动桌面界面，`main_background.py` 启动双机任务，`start_mcp.py` 启动开发服务。任务和预览页由 `config/mhxy_config.py` 注册。跑商逻辑在 `task/paoshang.py`，HDMI 预览页在 `ui/hdmi_preview.py`。

用 mhxy_ok 环境直接运行 `mhxy/main_gui.py` 打开界面。左侧 HDMI 预览默认使用采集卡 0。“跑商领票”任务卡仅在本机游戏窗口领票。双机跑商使用下方后台入口。

后台通过文件顶部的 `RUN_TASK` 选择任务，目前仅有 `paoshang`。新增任务时在 `mhxy/task/` 下创建包含 `Task` 类的模块，将模块名加入 `config/mhxy_config.py` 的 `TASKS`，GUI 和后台共用此列表。需要双机初始化时实现 `bind_hdmi(self, capture)`。

直接运行 `mhxy/main_background.py` 会打开实时监控，定位到游戏窗口后自动跑商。任务会向被控机发送真实输入，从长安出发领票、比价，经驿站到大唐国境。绿框标注 YOLO 目标，青圈标注游戏光标尖端，红十字显示最近 3 秒的移动目标。坐标相对游戏画面，关闭监视窗口请求停止任务。串口 RUN_PORT 本机为 COM3，家里为 COM4。采集卡索引 RUN_CAMERA 默认 0。

离线截图调试代码保留在 mhxy/tools/debug_hdmi.py。模型路径为 mhxy/assets/models/best.pt，换机时需单独复制。

离线回归：`& $py -m unittest discover -s mhxy/tests -p 'test_mhxy_*.py' -v`。所需依赖为 ok-script、一个 OpenCV 变体、pyserial、RapidOCR、ONNX Runtime、onnxocr-ppocrv6、Ultralytics 和匹配的 PyTorch/torchvision。当前环境使用 `opencv-python-headless`，不要同时安装 `opencv-python`。


### HDMI 实时监控

采集卡请求 1920×1080、60 FPS。监控栏约每秒更新一次，HDMI FPS 按实际读帧次数统计，预览 FPS 按提交显示的帧数统计。帧龄从脚本机读取完成算起，不含设备内部延迟。YOLO 帧号用于区分画面和标注，超过 350 毫秒或窗口位置变化后隐藏标注。任务只使用当前决策帧的识别结果。

采集启动后，`latest_frame()` 立即返回只读快照，`wait_frame(id)` 等待更新帧，`wait_frame()` 从请求时开始等。点击前继续使用新帧复核。需要修改原图时先调用 `copy()`。

预览最多每秒刷新 15 次，监控中的 YOLO 最多每秒发起 5 次推理，任务按需识别。光标标记仅在当前画面复核成功后显示，快速移动时可能短暂消失。点击校验独立使用全屏新帧，同时复核窗口和光标，预览结果不参与点击。


## NPC 与传送交互现场

双机键鼠操作也使用 `SAVE_INTERACTIONS`。每次激活窗口、按 TAB 或 F9、独立移动、点击和战斗逃跑都会按配置写入 `mhxy/logs/interactions/时间_输入_动作/`。点击过程中的轨迹与按下、释放合并为一次操作。后台只保存能定位到唯一游戏窗口的帧。输入记录里的 `before.png`、`after.png` 是操作前和结束后的采集画面，`info.json` 中的坐标为屏幕坐标。按键执行完成不保证游戏已经响应，业务结果看对应的交互记录。

双机打开 NPC 对话、选择选项、步行过图和点击传送点时自动采集。在 `mhxy/config/mhxy_config.py` 修改 `SAVE_INTERACTIONS` 后重启。默认 `all` 保存成功和失败尝试，`error` 只保存失败尝试，`off` 关闭交互截图。交互样本保存到 `mhxy/logs/interactions/`，每次按时间单独建目录，后缀为 `_交互_目标ID_结果`。普通超时和异常仍在 `mhxy/logs/screenshots/`。交互截图开关不影响超时和任务异常诊断。

- `before.png` 是交互开始帧。`target.png` 是定位目标后的决策帧，检测框对应此帧（没有单独的目标帧时对应 before）。
- `before_f9.png` 和 `after_f9.png` 是本次交互中按 F9 前和按键后取得的第一张窗口帧。玩家可能尚未隐藏，训练前应核对实际画面。
- `hover.png` 是按下前全屏校验时的游戏窗口裁剪。
- `after.png` 是点击发送完成后任务取得的第一张有效窗口帧，可能尚未响应。
- `result.png` 是本次尝试结束时的决策画面。未到达的阶段不补图。
- `info.json` 记录目标、尝试序号、检测框、置信度、点击状态、预计及实测落点、帧号、耗时等。坐标相对游戏窗口，窗口原点相对 HDMI 全屏。出现对话窗口不代表选项正确。

排查时提供对应时间的整个目录。图片可能含角色和聊天信息，分享前注意隐私。文件保存在本机，未设置自动删除。

## 跑商记录

- 查看商人最新实读价格用 `mhxy/data/prices/latest.json`，按大刷开始时间 → 地图 → 商人 → 商品分组。单价是玩家买入价，回收价是商人收购价，分别记录采集时间。回收价按二刷前、二刷后单独保存，阶段无法确定时归入时间未知，未读取的价格为 null，新一轮首次写入时替换前一轮快照。各地图最近一次比价见同目录的 `comparison.json`。
- 查看当前银票、持货和待确认操作用 `mhxy/data/trades/latest.json`。只有新进度写入后才生成。
- 两个目录的 `history/YYYY-MM-DD.jsonl` 每行一条记录。统计商品价格时筛选来源“实读”，统计成交时筛选操作“买入”和“卖出”。
- GUI 和后台启动时会迁移旧日志目录中的日期流水和最新快照，重名时保留旧文件。清理调试日志时保留 `mhxy/data`。
