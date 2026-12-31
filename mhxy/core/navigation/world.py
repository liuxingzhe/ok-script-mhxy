"""梦幻地图、地点、连接的统一索引。"""
import json
from collections import defaultdict

from mhxy.config.npc_labels import NPC_NAMES
from mhxy.config.device import ASSETS
from mhxy.core.checks import check_ratio


def is_merchant(point):
    """用交易用途区分商人和外形相同的帮派车夫。"""
    return point["yolo_class"] == "merchant" and "trade" in point["uses"]


class WorldMap:
    def __init__(self, data):
        if data["schema_version"] != 1:
            raise ValueError("不支持的地图版本")
        self.click = data["click_defaults"]  # 各地图共用的点击范围，可由具体地点覆盖
        check_ratio(self.click["portal_click_ratio"])
        check_ratio(self.click["npc_click_ratio"])
        defaults = data["interaction_defaults"]
        self.interactions = {}  # 地点 ID 到合并后的交互参数
        self.maps = {}  # 地图 ID 到地图配置
        self.names = {}  # 地图名称、别名和 ID 到标准 ID
        self.points = {}  # 地点 ID 到 NPC 或传送点配置
        self.point_scene = {}  # 地点 ID 到所属地图，区别于传送目的地
        self.links = defaultdict(list)  # 按出发地图 ID 分组的有向路线
        for scene in data["maps"]:
            key = scene["id"]
            if key in self.maps:
                raise ValueError(f"重复地图 {key}")
            self.maps[key] = scene
            for name in (key, scene["name"], *scene["aliases"]):
                if self.names.setdefault(name, key) != key:
                    raise ValueError(f"地图别名冲突 {name}")
            for point in scene["points"]:
                if point["yolo_class"] not in NPC_NAMES:
                    raise ValueError(f"未知 NPC 类别 {point}")
                pid = point["id"]
                if pid in self.points or not pid.startswith(key + "."):
                    raise ValueError(f"地点重复或归属错误 {pid}")
                pos = point["position"]
                if pos is not None or point["position_status"] == "verified":
                    if not isinstance(pos, list) or len(pos) != 2 or not all(type(n) is int and n >= 0 for n in pos):
                        raise ValueError(f"无效坐标 {pid}")
                radius = point.get("map_click_radius", self.click["map_click_radius"])
                if len(radius) != 2 or any(type(n) is not int or n < 0 for n in radius):
                    raise ValueError(f"无效地图点击半径 {pid}")
                if "npc_click_ratio" in point:
                    check_ratio(point["npc_click_ratio"])
                rule = defaults["npc"].copy()
                if is_merchant(point):
                    rule.update(defaults["merchant"])
                rule.update(point.get("interaction", {}))
                if type(rule["attempts"]) is not int or rule["attempts"] < 1:
                    raise ValueError(f"无效交互次数 {pid}")
                if type(rule["timeout"]) not in (int, float) or not 0 < rule["timeout"] < float("inf"):
                    raise ValueError(f"无效交互等待时间 {pid}")
                for field in rule.keys() - {"attempts", "timeout"}:
                    if not isinstance(rule[field], str) or not rule[field].strip():
                        raise ValueError(f"无效交互文字 {pid}.{field}")
                self.interactions[pid] = rule
                self.points[pid] = point
                self.point_scene[pid] = scene

        ids = set()
        for link in data["links"]:
            lid = link["id"]
            if lid in ids or link["from"] not in self.points or link["to_map"] not in self.maps:
                raise ValueError(f"重复或失效连接 {lid}")
            ids.add(lid)
            if link["status"] not in {"pending", "configured", "observed"}:
                raise ValueError(f"未知连接状态 {lid}")
            if link["action"] == "talk_transfer":
                if not link.get("option_text") or link.get("option_match") not in {"exact", "contains"}:
                    raise ValueError(f"传送对话缺少匹配规则 {lid}")
            elif link["action"] != "walk_to_entrance":
                raise ValueError(f"未知传送方式 {lid}")
            self.links[self.point_scene[link["from"]]["id"]].append(link)

    def scene(self, name):
        """按地图 ID、游戏名称或别名取得地图配置。"""
        if name not in self.names:
            raise ValueError(f"未知地图 {name}")
        return self.maps[self.names[name]]

    def map_radius(self, scene, target):
        """按已标定坐标查横纵容差，未单独配置时使用默认地图格数。"""
        for point in self.scene(scene)["points"]:
            if point["position"] == list(target) and point["position_status"] == "verified":
                return point.get("map_click_radius", self.click["map_click_radius"])
        return self.click["map_click_radius"]

    def market_pair(self, key):
        """按地图配置的访问顺序返回商人和货商的 ID。"""
        scene = self.scene(key)
        return tuple(f"{scene['id']}.{role}" for role in scene["market_order"])

    def navigation(self, pid):
        """按地点所在地图选择直接找目标、TAB 寻路或坐标寻路。"""
        scene = self.point_scene[pid]
        if not scene["supports_tab_map"]:
            return "visible"
        mode = scene.get("navigation", "tab")
        if mode not in ("coordinate", "tab"):
            raise RuntimeError(f"尚未接入目标地点的寻路：{pid}")
        return mode

    def position(self, pid):
        """只返回已经核实的游戏坐标，未标定时拒绝自动寻路。"""
        point = self.points[pid]
        if point["position_status"] != "verified":
            raise ValueError(f"地点坐标未确认 {pid}")
        return tuple(point["position"])

    def outgoing(self, key, carrying_ticket):
        """枚举可用出发路线，持票时只允许明确开放的步行或对话传送。"""
        for link in self.links.get(key, ()):
            if link["status"] == "pending":
                continue
            if carrying_ticket and (link.get("trading_allowed") is not True
                                    or link["action"] not in ("walk_to_entrance", "talk_transfer")):
                continue
            if link["action"] == "walk_to_entrance" and self.points[link["from"]]["position_status"] != "verified":
                continue
            yield link


MAP_FILE = ASSETS / "world_map.json"
WORLD = WorldMap(json.loads(MAP_FILE.read_text(encoding="utf-8-sig")))
