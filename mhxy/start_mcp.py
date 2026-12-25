"""独立的本地 MCP 开发入口；普通 GUI 不需要运行它。"""
import sys

if __package__ in (None, ""):
    from start_gui import prepare_project
else:
    from .start_gui import prepare_project


if __name__ == "__main__":
    prepare_project()
    from ok.cli import main

    sys.argv[1:1] = ["mcp", "--config", "mhxy.config.mhxy_config:config"]
    raise SystemExit(main())
