"""用户 GUI 入口；可由 pythonw.exe 直接启动。"""
import os
import sys
from pathlib import Path


def prepare_project():
    """让配置、日志和截图留在应用目录，兼容从其他目录启动。"""
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)
    from mhxy.task.business.records import migrate_records
    for kind in ("prices", "trades"):
        migrate_records(root, kind)
    return root


def main():
    """启动图形界面，退出时释放应用资源。"""
    root = prepare_project()
    if sys.stdout is None or sys.stderr is None:
        logs = root / "logs"
        logs.mkdir(exist_ok=True)
        stream = (logs / "startup.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = stream

    from ok import OK
    from mhxy.config.mhxy_config import config

    app = OK(config.copy())
    try:
        app.start()
    finally:
        app.quit()


if __name__ == "__main__":
    main()
