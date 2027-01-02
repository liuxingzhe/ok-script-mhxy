"""NPC 模型类别。前 12 项顺序对应原 NPC 模型，新增类别放在末尾。"""

NPC_NAMES = {
    "portal": "传送点",
    "merchant": "商人",
    "land_god": "土地",
    "didun_gui": "地遁鬼",
    "guild_manager": "帮派主管",
    "guild_teleporter": "帮派接引人",
    "guard": "接引守卫",
    "bai_wuchang": "白无常",
    "vault_manager": "白虎堂总管",
    "vault_entrance": "金库入口",
    "station": "驿站老板",
    "automaton": "黄色机关人",
}
NPC_IDS = {name: key for key, name in NPC_NAMES.items()}
NPC_IDS["帮派车夫"] = "merchant"
NPC_IDS["船夫"] = NPC_IDS["东海湾船夫"] = NPC_IDS["boatman"] = "station"
