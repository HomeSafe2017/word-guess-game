#!/usr/bin/env python3
"""🔮 词语温度计 - BERT 猜词游戏 v3

用 Sentence-BERT 计算你猜的词和目标词的语义相似度，
通过"温度"直观反馈有多接近，猜错多次会给出文字提示。

特性：
- 300+ 中文词库，每词 3-5 条趣味提示
- 基于语义相似度的温度反馈（冷/凉/温/热/命中）
- 动态提示系统：猜错 5-8 次随机发放不重复提示
- 认输功能、猜测历史记录
- ModelScope 优先下载，国内无需翻墙
"""

import os, random, json, socket
from flask import Flask, request, jsonify, render_template_string
from sentence_transformers import SentenceTransformer, util

# ─── 配置 ────────────────────────────────────────────────
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")


def load_config():
    """加载 config.json，不存在则创建默认配置。"""
    default = {
        "port": 5000,
        "host": "0.0.0.0",
        "debug": False,
        "model_name": "paraphrase-multilingual-MiniLM-L12-v2",
        "model_cache_dir": "models",
        "download_source": "modelscope",
    }
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cfg = {**default, **cfg}  # 合并，默认值兜底
    else:
        cfg = default
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
            print(f"[Config] 已创建默认配置: {CONFIG_PATH}")
    return cfg


cfg = load_config()

# ─── 模型加载 ────────────────────────────────────────────


def load_model():
    """加载 Sentence-BERT 模型，优先从 ModelScope 下载。"""
    model_name = cfg["model_name"]
    cache_dir = os.path.join(os.path.dirname(__file__), cfg["model_cache_dir"])
    os.makedirs(cache_dir, exist_ok=True)

    # 尝试 1: ModelScope
    if cfg["download_source"] in ("modelscope", "auto"):
        try:
            from modelscope.hub.snapshot_download import snapshot_download
            ms_path = f"sentence-transformers/{model_name}"
            print(f"[Model] 正在从 ModelScope 下载 {ms_path}...")
            model_dir = snapshot_download(ms_path, cache_dir=cache_dir)
            print(f"[Model] ✓ 模型下载完成: {model_dir}")
            return SentenceTransformer(model_dir)
        except Exception as e:
            print(f"[Model] ModelScope 下载失败: {e}")

    # 尝试 2: HuggingFace Hub
    if cfg["download_source"] in ("huggingface", "auto"):
        try:
            print(f"[Model] 正在从 HuggingFace 下载 {model_name}...")
            model = SentenceTransformer(model_name, cache_folder=cache_dir)
            print("[Model] ✓ 模型加载完成 (HuggingFace)")
            return model
        except Exception as e:
            print(f"[Model] HuggingFace 加载失败: {e}")

    # 尝试 3: 本地缓存中查找
    print(f"[Model] 从缓存目录加载: {cache_dir}")
    model = SentenceTransformer(cache_dir)
    print("[Model] ✓ 模型从缓存加载完成")
    return model


print("[Model] 正在加载模型，首次运行将下载模型文件 (~470MB)...")
model = load_model()
target_cache = {}

app = Flask(__name__)

# ─── 词库（每词 3-6 条趣味提示） ──────────────────────
WORD_POOL = [
    # ── 自然类 ──
    {"word": "大海", "hints": ["水多到让你忘记自己不会游泳",
                               "面积比陆地大", "有波浪和潮汐", "咸的", "覆盖地球约71%"]},
    {"word": "星空", "hints": ["白天欠下的债，晚上一点点还", "梵高的精神状态具象化",
                               "每一粒都是几百年前的遗照",
                               "有人对着你们这些光点许愿也太抽象了",
                               "比你的朋友圈还亮", "宇宙级的弹幕"]},
    {"word": "沙漠", "hints": ["上帝撒了一把沙，说就叫它考验吧",
                               "骆驼的996福报在这里",
                               "白天铁板烧，晚上速冻水饺",
                               "海市蜃楼是这里唯一的画饼",
                               "Wi-Fi信号比你的存款还少",
                               "卖水的在这里能当首富"]},
    {"word": "森林", "hints": ["树太多以至于看不清路，像极了人生",
                               "光合作用制造了氧气和你摸鱼的借口",
                               "熊出没请注意——说的不是动画片",
                               "地球的肺，人类的痒痒挠",
                               "一棵树倒下的声音需要你亲自去看"]},
    {"word": "彩虹", "hints": ["暴雨过后的官方滤镜", "大自然7块钱的特效",
                               "尽头没有金子但有iPhone广告",
                               "红橙黄绿青蓝紫，比你的色卡还全",
                               "每次出现都有人指着说：快看！"]},
    {"word": "瀑布", "hints": ["水想不开跳崖了", "流量比你的视频号还大",
                               "李白写诗说它有三千尺，他肯定没量过",
                               "站在下面有种被大自然PUA的感觉",
                               "水花比你的工资条还碎"]},
    {"word": "火山", "hints": ["地球的青春痘，挤一下毁一片",
                               "岩浆在底下比你的甲方还暴躁",
                               "庞贝古城的终极甲方", "喷一次够吹几千年",
                               "夏威夷居民每天和它当邻居"]},
    {"word": "冰川", "hints": ["地球冰箱里冻了几万年的老冰棍",
                               "融化的速度比你的耐心还快",
                               "泰坦尼克号的终极BOSS", "北极熊的拆迁房",
                               "海平面上升的罪魁祸首"]},
    {"word": "草原", "hints": ["一眼望去全是绿，比你的股票好看",
                               "风吹草低见牛羊，低头全是便便",
                               "蒙古包是这里的移动城堡", "这里的KPI是长草",
                               "策马奔腾共享人世繁华——还珠格格的bgm响起"]},
    {"word": "夕阳", "hints": ["太阳在打卡下班，比你走得准时",
                               "最美不过……那啥来着？",
                               "橘色天际线的限定款皮肤",
                               "约会标配背景板，气氛组天花板",
                               "一天中最适合emo的时刻"]},
    {"word": "月亮", "hints": ["负责夜晚补光，但经常旷工",
                               "本身不发光却最亮，像极了你的老板",
                               "人类上去过又跑了，说那里不适合买房",
                               "阴晴圆缺比你的心情还反复",
                               "李白为了它淹死的（据说）"]},
    {"word": "微风", "hints": ["空气在悄悄摸鱼被你发现了",
                               "看不见摸得着，和甲方需求一样玄",
                               "轻轻吹一下，你的发型就乱了",
                               "春天的限定款皮肤，免费领取",
                               "树叶动了——不是风动，是你的心在动"]},
    {"word": "闪电", "hints": ["老天爷在给地球拍X光片",
                               "先看见后听见，比网络延迟还离谱",
                               "一道下来树就劈了，比甲方还狠",
                               "雷公电母的夫妻混合双打",
                               "速度很快但转瞬即逝，像你的灵感"]},
    {"word": "极光", "hints": ["地球在放极乐净土给太阳看",
                               "只有在北欧才能刷到的限定皮肤",
                               "绿了吧唧的天空之舞",
                               "比你的RGB电竞椅酷多了",
                               "这辈子一定要去看一次……然后发现手机拍不出来"]},
    # ── 动物类 ──
    {"word": "熊猫", "hints": ["拍了一辈子黑白照但全世界都爱它",
                               "每天的工作是吃竹子、睡觉、让人类尖叫",
                               "四川的顶级社恐，见面全靠直播",
                               "明明可以当猛兽却选择当萌宠",
                               "它最大的烦恼是找不到彩色照片的证件照",
                               "靠卖萌拿到国家级编制"]},
    {"word": "海豚", "hints": ["海里的交际花，见谁都很开心",
                               "智商超高的海洋pua大师，会救人也救过反派",
                               "用超声波聊天，比人类用微信高级",
                               "跳出水面的那一刻，它觉得自己会飞",
                               "海洋馆里被迫996的打工人"]},
    {"word": "蝴蝶", "hints": ["靠脱一层皮完成了从土到潮的逆袭",
                               "煽动翅膀能让地球另一边刮台风，离谱",
                               "一生只爱一个人……朵花",
                               "破茧成蝶之前，谁还不是个虫呢",
                               "采蜜顺便给植物拉皮条，大自然的媒婆"]},
    {"word": "凤凰", "hints": ["死了一次就变强了，比热血漫主角还离谱",
                               "浴火重生的意思是：炸了再来",
                               "百鸟之王的编制没人敢抢",
                               "和龙组CP了几千年，至今没官宣",
                               "每次出场都自带火焰特效，经费在燃烧"]},
    {"word": "孔雀", "hints": ["自以为很帅其实只是个展示柜",
                               "尾巴上全是眼睛，密恐看了想打人",
                               "印度国鸟，但在中国动物园卖艺",
                               "它开屏的时候你掏出手机，它就关了——专业耍你",
                               "自以为很美，确实很美"]},
    {"word": "狮子", "hints": ["草原上的大佬，但每天要睡20个小时",
                               "雄狮有鬃毛是因为发际线高",
                               "辛巴的爹死了就不肯回去了",
                               "百兽之王的KPI是守住地盘和母狮子",
                               "吼一声全草原都安静了——跟班主任进教室一样"]},
    {"word": "鲸鱼", "hints": ["地球上最大的搬砖工，用肺不上班",
                               "用肺呼吸的海洋叛徒，每15分钟上去换气一次",
                               "喷水柱的样子像大自然的洒水车",
                               "歌声能传几百公里，是海洋里的Taylor Swift",
                               "不是鱼，但它不在乎你怎么叫它"]},
    {"word": "天鹅", "hints": ["优雅地在水面上划水，水下脚在疯狂蹬",
                               "颈子比你的职业生涯还长",
                               "一生只有一个伴侣，比人类的离婚率强多了",
                               "丑小鸭的终极逆袭模板",
                               "湖面上飘着的白天使，脾气比想象中暴躁"]},
    {"word": "狐狸", "hints": ["动物界的影帝，演技比某些流量明星好",
                               "尾巴大得能当围巾，但它不想",
                               "童话里永远是反派，其实它只是聪明",
                               "吃不到葡萄说葡萄酸的第一位代言人",
                               "修炼千年变人形去报恩，但现在没人信了"]},
    {"word": "白鹤", "hints": ["鸟界腿精，大长腿代言鸟",
                               "一身白衣比你的衬衫还干净",
                               "在中国活了很久，长寿到被当成了象征",
                               "丹顶鹤的一枝花，但头顶秃了",
                               "飞起来像仙侠剧里的坐骑"]},
    {"word": "老鹰", "hints": ["视力5.3还带变焦，比你查视力强多了",
                               "天空的霸总，俯瞰众生的打工人",
                               "美国国鸟但中国的更帅",
                               "爪子锐利到能抓起一只羊，然后发现抓不动",
                               "飞得高摔得惨——但它从不摔"]},
    # ── 情感类 ──
    {"word": "幸福", "hints": ["你刷到这条的时候正在找的东西",
                               "有钱不一定有，没钱一定没有？不一定",
                               "在你追它的时候它就跑了",
                               "小时候一颗糖就能换，现在一套房都不够",
                               "哲学家研究了2000年也没定义清楚的东西"]},
    {"word": "自由", "hints": ["周一到周五的幻想，周六周日的现实",
                               "你觉得鸟很自由，鸟觉得它只是在找吃的",
                               "比奢侈品还贵，比空气还难抓住",
                               "不想干嘛就不干嘛，但你先得有钱",
                               "关掉闹钟继续睡的那一瞬间"]},
    {"word": "梦想", "hints": ["睡觉时免费，醒来要付费",
                               "喊着\"要有梦想\"的人往往在卖你课",
                               "每个人都有一个，但大部分人是想想而已",
                               "马云说万一实现了呢——然后你信了",
                               "比现实大两号，但穿着硌脚"]},
    {"word": "勇气", "hints": ["不是不害怕，是害怕还要上——跟上班一样",
                               "面对老板的PUA还能笑着说好的",
                               "表白的那一刻心脏跳得像地震",
                               "迈出第一步的开关，虽然腿在抖",
                               "超级英雄的第一课，但你没有超能力"]},
    {"word": "温柔", "hints": ["不是软弱，是把獠牙收起来",
                               "春天的风给你的感觉，但空调也能模拟",
                               "说话声音小到让对方凑近听",
                               "一种被低估的超能力",
                               "比大嗓门有力量一百倍"]},
    {"word": "希望", "hints": ["潘多拉盒子里最后剩下的东西——可惜没说明书",
                               "绝望的PLUS版，贵但值得",
                               "明天会更好——不管今天有多烂",
                               "黑暗里的一道光，但有时候是火车",
                               "支撑人类活下去的bug级设定"]},
    {"word": "浪漫", "hints": ["费钱费力还不实用的东西，但人人都想要",
                               "法国人说这是他们的特产，但其实是进口的",
                               "鲜花+烛光+音乐=标准模板，能不能换个创意",
                               "不是刻意的，但刻意了也还行",
                               "爱情里的氛围组，没有也能过"]},
    {"word": "孤独", "hints": ["一个人的狂欢，一群人的孤单——歌词早就说了",
                               "不是没人陪，是有人陪还是觉得一个人",
                               "深夜点开聊天框又关上的那一刻",
                               "现代人的通病和医保都不报销",
                               "和自己相处的必修课，但没人想选修"]},
    {"word": "温暖", "hints": ["冬天被窝里不想出来的那个理由",
                               "一碗热汤比100句多喝热水管用",
                               "不是体温，是心跳的感觉",
                               "冷的时候才懂它的好——跟人一样",
                               "阳光照在背上的那种懒洋洋的安心"]},
    {"word": "信任", "hints": ["比黄金还贵，比玻璃还脆",
                               "建立需要三年，打破只需要三秒",
                               "借钱不还就是消耗它最快的方式",
                               "合作的前提但你总是被骗",
                               "世界上最稀缺的资源之一"]},
    {"word": "思念", "hints": ["半夜不睡觉想一个人的合法理由",
                               "距离产生美，但多了就只剩思念",
                               "手机响了以为是他/她——结果是10086",
                               "唯心和唯物之间反复横跳的东西",
                               "异地恋的日常KPI"]},
    {"word": "感恩", "hints": ["说出来矫情不说出来忘恩负义的东西",
                               "知足常乐的官方说法",
                               "拥有一切的时候最不会想到它",
                               "失去后才懂的珍惜的逆向操作",
                               "父母最想从你嘴里听到但你说不出口的话"]},
    # ── 食物类 ──
    {"word": "火锅", "hints": ["一锅红油里煮着社交牛逼症",
                               "重庆人的命，北京人的局，广东人的上火",
                               "微辣是最后的妥协，下次还敢点特辣",
                               "没有什么是一顿解决不了的，如果有就两顿",
                               "吃完衣服上的味道够你回忆三天",
                               "在滚烫的油里游泳的食材，出来就熟了"]},
    {"word": "饺子", "hints": ["北方人的年味，南方人的点心",
                               "长得像元宝但里面的馅总是不对",
                               "蘸醋是灵魂，不蘸醋就是面疙瘩",
                               "冬至必须吃的KPI，不然耳朵会冻掉（玄学）",
                               "包的时候叫团圆，吃的时候叫长胖"]},
    {"word": "月饼", "hints": ["每年只营业一次，但一次卖你一年的价",
                               "长得像饼但叫月，里面什么馅都有",
                               "五仁被全网黑了好几年现在又翻红了",
                               "中秋节的硬通货，送礼的循环利用",
                               "包装比内容贵10倍的盒子里的东西"]},
    {"word": "烧烤", "hints": ["夏天在路边冒着烟就能把一群人聚在一起",
                               "夏天的命是它和冰啤酒给的",
                               "炭火味就是快乐的味道，致癌物不管了",
                               "路边摊的王者，米其林看不上但你不care",
                               "肉在烤架上滋滋响的声音比ASMR还治愈"]},
    {"word": "冰淇淋", "hints": ["夏天的续命神器，冬天的emo解药",
                               "融化速度比你的耐心还快",
                               "甜到让你忘记卡路里的存在",
                               "小时候5毛一支，现在一个球30",
                               "舔着吃是文明人，咬着吃是狼人"]},
    {"word": "巧克力", "hints": ["爱情的官方指定零食",
                               "甜中带苦像极了恋爱本身",
                               "融化在嘴里的感觉比情话还动人",
                               "送多了胖，送少了抠，送礼界的修罗场",
                               "可可脂含量越高越苦，像成年人的生活"]},
    {"word": "咖啡", "hints": ["打工人血液的合法替代品",
                               "早上不喝等于没开机",
                               "苦到皱眉但你还得喝，像极了生活",
                               "星巴克卖的不是咖啡是装逼税",
                               "喝了睡不着但明天还要喝"]},
    {"word": "寿司", "hints": ["日本最成功的文化输出，比二次元还成功",
                               "米饭+生鱼片=贵的要命但确实好吃",
                               "蘸酱油要蘸一面，不然会被师傅骂",
                               "芥末不是辣是呛，第一次吃以为要升天了",
                               "回转寿司上的盘子，吃的不是寿司是数量"]},
    {"word": "面条", "hints": ["生日那天的限定款主食",
                               "很长，寓意长寿，但咬断了就——没了",
                               "炸酱面、担担面、热干面、兰州拉面——内卷之王",
                               "吸溜吸溜的声音在亚洲是礼貌，在欧美是没礼貌",
                               "煮久了会坨，像你的耐心"]},
    # ── 物品类 ──
    {"word": "雨伞", "hints": ["天气预报永远不准的时候你最需要它",
                               "下雨天你带它它不下，你不带它它就下",
                               "透明伞是网红专用，黑伞是低调大佬",
                               "风大的时候它直接翻面，比你的股票还快",
                               "共享雨伞为什么倒闭了？因为没人还"]},
    {"word": "风筝", "hints": ["有线的时候飞得高，断了就自由了——然后掉了",
                               "春天的天空全是它在内卷",
                               "潍坊是它的耶路撒冷",
                               "你以为你在放它，其实是它在放你",
                               "飞得再高也得有人牵着，像极了……算了不说了"]},
    {"word": "镜子", "hints": ["每天照一次，发现又老了",
                               "碎了不能重圆，破了就是破了",
                               "看到的自己是左右颠倒的，你从没见过真实的自己",
                               "照妖镜里照不出妖，只能照出早上没洗脸的你",
                               "哈利波特里的报纸在里面动，但我们的不会"]},
    {"word": "灯笼", "hints": ["元宵节限定款皮肤，红到发紫",
                               "古代的手电筒plus版",
                               "里面放蜡烛的时候怕烧着，放灯泡又没内味",
                               "挂在高处象征喜庆，掉下来是火灾隐患",
                               "庙会上人手一个，回家就吃灰"]},
    {"word": "吉他", "hints": ["大学宿舍里落灰率最高的室友",
                               "六根弦弹不出爱情但能弹出和弦",
                               "可以弹唱但不能拯救你的跑调",
                               "摇滚的魂，民谣的脸",
                               "木的比电的便宜——但你都弹不好"]},
    {"word": "时钟", "hints": ["滴答滴答的声音是焦虑的BGM",
                               "每个人都有的东西但总是不够用",
                               "瑞士人把它做成了奢侈品",
                               "指针在转的时候你的生命在流逝——别看了",
                               "时间的管理者，但你的时间它管不了"]},
    {"word": "钥匙", "hints": ["每个人都揣着一串，但开不了的那把最想要",
                               "最小的金属制品，丢了最大的麻烦",
                               "每个人兜里都有一把别人的钥匙",
                               "开锁师傅3秒能开的锁，你三小时也打不开",
                               "交房的时候拿到的快乐比结婚证还实在"]},
    {"word": "地图", "hints": ["导航的前身，折叠的艺术",
                               "纸质版已经绝迹，电子版天天在用",
                               "上面有蓝色的是海，绿色的是树，红色的是你在哪",
                               "旅行的时候必备，但现在只看手机",
                               "摊开的时候能看到全世界，合上就是张纸"]},
    {"word": "烛光", "hints": ["最浪漫的光源也是最小的火源",
                               "微弱到只能照一张脸，刚好够告白",
                               "停电的时候才想起它的好——跟某些人一样",
                               "流下的蜡泪比你的感动还多",
                               "晚餐的氛围全靠它撑，但看不清菜"]},
    {"word": "信封", "hints": ["现在的年轻人：这是什么？可以吃吗？",
                               "装过情书也装过辞职信，两种人生的开关",
                               "上面贴的邮票比信本身值钱",
                               "微信红包把它干掉了",
                               "拆开的那一刻心跳加速，现在只有快递才有这种感觉了"]},
    # ── 地点类 ──
    {"word": "长城", "hints": ["修了几千年也没挡住敌人，但挡住了游客",
                               "太空中能看到？其实不能，但导游都这么说",
                               "秦始皇的烂尾楼后来被补上了",
                               "上去一趟腿废三天，但不去等于没来过中国",
                               "烽火戏诸侯的案发现场"]},
    {"word": "故宫", "hints": ["皇上上班的地方，996的祖师爷",
                               "房子比你的小区大但没暖气",
                               "红墙黄瓦下的宫斗比甄嬛传精彩",
                               "票永远抢不到，去了只能看后脑勺",
                               "里面一件藏品比你全家的资产还贵"]},
    {"word": "西湖", "hints": ["白娘子和许仙的相亲地点",
                               "断桥没断，就像你碎了的心其实也没碎",
                               "苏轼写诗说它是西子，结果现在全是自拍",
                               "一到节假日，桥上的人比鱼还多",
                               "雷峰塔倒的时候白素贞出来了——你们信吗"]},
    {"word": "江南", "hints": ["小桥流水人家——还有做核酸的队",
                               "烟雨蒙蒙中你撑伞我撑你",
                               "才子佳人的故乡，现在全是游客",
                               "杏花春雨里适合谈恋爱也适合发霉",
                               "自古繁华，现在房价更繁华"]},
    {"word": "敦煌", "hints": ["沙漠深处藏着一个几千年前的巨型朋友圈",
                               "壁画上飞天的是仙女不是蜘蛛侠",
                               "藏经洞里发现了什么？反正不是我的密码",
                               "丝绸之路的服务区，现在变成了5A景区",
                               "看一眼少一眼的保护动物级景点"]},
    {"word": "雪山", "hints": ["山顶白到发光，像程序员的发际线",
                               "看着近走起来远，和你的目标一样",
                               "登顶的人看到的风景发朋友圈能赞三年",
                               "雪崩的时候没有一片雪花是无辜的——网暴同理",
                               "夏天的棉被，冬天的冰箱"]},
    {"word": "桃花源", "hints": ["陶渊明嗑大了写的请假条",
                               "与世隔绝的理想国——但没WiFi你去吗",
                               "武陵人闯入后发现：这里不用交房租！",
                               "进去不想出来的地方比你的床还难找",
                               "人人向往但没人真的愿意去（没外卖）"]},
    # ── 抽象类 ──
    {"word": "宇宙", "hints": ["无边无际到你连房贷都忘了",
                               "还在膨胀，和你的肚子一样",
                               "人类探索了不到5%，剩下的95%是未知和你的迷茫",
                               "星星之间的距离用光年算，异地恋算什么",
                               "上帝造世界的时候到底在想什么"]},
    {"word": "时间", "hints": ["摸鱼的时候很慢，deadline的时候飞快",
                               "对谁都公平——所以不公平才是最公平的",
                               "爱因斯坦说它是相对的，老板说它是金钱",
                               "买不到也租不到，只能等它过去",
                               "最稀缺的资源，比你账户里的余额还少"]},
    {"word": "记忆", "hints": ["大脑的硬盘，但经常丢数据",
                               "美好的记不住，尴尬的忘不掉",
                               "拍照是为了记住，结果只记住了拍照",
                               "时间久了会模糊，就像你的大学高数",
                               "有些人拼命想忘掉，有些人拼命想记住"]},
    {"word": "缘分", "hints": ["有缘千里来相会，无缘对面不相识——美团除外",
                               "妙不可言到像玄学，其实就是概率",
                               "人与人之间的量子纠缠（不是）",
                               "可遇不可求，和爱情一样",
                               "让中国人相信命中注定的最大谎言"]},
    {"word": "旅程", "hints": ["重要的不是目的地，是发朋友圈",
                               "上车睡觉下车拍照的流水线",
                               "人生就像一段……别说了，鸡汤够了",
                               "出发前的期待 > 路上的体验 > 回家的疲惫",
                               "你规划好的路线往往不会按计划走"]},
    {"word": "秘密", "hints": ["知道的人越少越好，但你还是告诉了闺蜜",
                               "藏在心里的东西比树洞还深",
                               "被发现的那一刻心跳比蹦极还快",
                               "每个人都有的东西，但没人知道别人的",
                               "喝酒之后最容易泄露的资产"]},
    {"word": "童话", "hints": ["王子和公主的故事里从来没提过房贷",
                               "小时候信以为真，长大了发现全是假的",
                               "白雪公主和七个小矮人是合法合租吗",
                               "结局永远是\"幸福快乐地生活在一起\"——然后呢？",
                               "后妈在童话里永远是反派，但现实中的后妈呢"]},
    {"word": "烟火", "hints": ["一秒钟的绚丽，一地的废纸",
                               "过年时的朋友圈比拼大赛",
                               "在夜空中炸开的那一刻所有人都抬头",
                               "美丽是因为短暂，和青春一样",
                               "放的时候哇哇哇，放完了只剩一氧化碳"]},
    {"word": "流星", "hints": ["天上掉下来的石头，被你说成许愿工具",
                               "看到它的时候你的第一反应是许愿不是跑",
                               "拖着的尾巴比你的年终总结还长",
                               "不是星星是陨石，但不影响你许愿",
                               "几秒钟就没了，比你的注意力还短"]},
    # ── 颜色类 ──
    {"word": "红色", "hints": ["过年时无处不在，像债主的眼睛",
                               "玫瑰的颜色，也是警告标志的意思",
                               "在中国代表喜庆，在股市代表——哦现在不说了",
                               "最醒目的颜色，穿它你不可能低调",
                               "本命年穿它辟邪，不穿的话……反正你也不敢赌"]},
    {"word": "蓝色", "hints": ["你每天对着它最长时间但说不清它是什么",
                               "忧郁的代名词，其实只是低调",
                               "毕加索的蓝色时期是因为他穷——真的",
                               "最让人平静的颜色，但看到蓝色屏幕就不平静了",
                               "你的微信图标是这个颜色，然后你一天看它100次"]},
    {"word": "金色", "hints": ["财富的颜色，也是你账户里没有的颜色",
                               "太阳的官方皮肤",
                               "秋天树叶的请假理由",
                               "闪得让人睁不开眼，但谁不爱呢",
                               "最贵的金属的颜色，但你带金的项链会被说土"]},
    {"word": "银色", "hints": ["月光的滤镜，比金色低调但更高级",
                               "圣诞树的装饰色，拆下来后一地亮片",
                               "老年人的发色证明——藏不住了",
                               "银子的价格比金便宜，但银饰更好看",
                               "星空的背景色，摄影爱好者的噩梦"]},
    {"word": "紫色", "hints": ["一种存在感很低但偶尔又很骚的颜色",
                               "薰衣草田里全是拍照的网红",
                               "很少出现在大自然——大自然觉得它太骚了",
                               "王室的专属色，现在被淘宝9.9包邮了",
                               "你的RGB键盘上一定有这个灯效"]},
    {"word": "白色", "hints": ["什么颜色都包含但看起来什么也没有",
                               "婚纱的颜色，也是医院的氛围色",
                               "穿它的人怕脏，不穿它的人怕热",
                               "白纸一张等着被涂满，像你的2024年目标",
                               "冬天的本色出演，夏天看见它更热了"]},
    {"word": "绿色", "hints": ["大自然的统治色，也是基金的代表色",
                               "环保人士的皮肤，也是韭菜的眼泪",
                               "看着让人平静——除了K线图里的",
                               "森林的出厂设置，但你想到的是抹茶",
                               "红绿灯里它的意思是：快走！"]},
    {"word": "黄昏", "hints": ["太阳在下班打卡，天边的橙色是加班费",
                               "一天中最美的时刻，因为不用工作了",
                               "倦鸟归巢，打工人归家——地铁上挤成照片",
                               "浪漫的代名词，但蚊子也是这时候出来的",
                               "华灯初上，你以为的浪漫其实是在等外卖"]},
    {"word": "黎明", "hints": ["天亮了，该睡觉了——夜猫子的黎明",
                               "最黑暗的时刻刚过，但你只想再睡五分钟",
                               "公鸡打鸣的时候你想炖了它",
                               "新的一天开始了——但你的昨天还没结束呢",
                               "熬过这个点就能看到光，和人生一样"]},
]


# ─── 游戏核心 ────────────────────────────────────────────

class Game:
    def __init__(self, entry):
        self.entry = entry
        self.target = entry["word"]
        self.hints = list(entry["hints"])
        self.shown_hint_indices = set()
        self.next_hint_at = random.randint(5, 8)
        self.history = []
        self.won = False
        self.gave_up = False
        self.emb = model.encode(self.target, convert_to_tensor=True)

    def guess(self, word):
        word = word.strip()
        if not word:
            return {"error": "请输入一个词语"}
        if self.won:
            return {"error": "游戏已结束", "won": True, "target": self.target}
        if self.gave_up:
            return {"error": "游戏已结束（已认输）", "gave_up": True, "target": self.target}

        guess_emb = model.encode(word, convert_to_tensor=True)
        sim = util.cos_sim(guess_emb, target_cache.get('emb', self.emb)).item()
        score = round(sim * 100)
        is_exact = word == self.target or score >= 99

        self.history.append({"word": word, "score": score, "is_exact": is_exact})

        if is_exact:
            self.won = True
            return {
                "result": "win", "score": 100,
                "target": self.target, "attempts": len(self.history),
                "history": sorted(self.history, key=lambda x: -x["score"]),
                "message": f"🎉 恭喜！答案就是「{self.target}」！用了 {len(self.history)} 次猜中！"
            }

        # 温度提示
        temp = f"🔥 非常接近了！" if score >= 80 else \
               f"🔥 很热的！" if score >= 60 else \
               f"🌤 温温的，" if score >= 40 else \
               f"🌥 有点凉，" if score >= 20 else "🥶 很冷！"
        hint_text = f"{temp} 相似度 {score}%"

        # 随机提示（每 5-8 次给一条，不重复）
        fail_count = len([h for h in self.history if not h["is_exact"]])
        hint_trigger_count = len(self.shown_hint_indices)
        unshown = [i for i in range(len(self.hints)) if i not in self.shown_hint_indices]

        if unshown and fail_count >= self.next_hint_at:
            idx = random.choice(unshown)
            self.shown_hint_indices.add(idx)
            self.next_hint_at = fail_count + random.randint(5, 8)
            hint_text += f"\n💡 提示 {hint_trigger_count + 1}：{self.hints[idx]}"

        return {
            "result": "continue", "score": score,
            "attempts": len(self.history),
            "history": sorted(self.history, key=lambda x: -x["score"]),
            "hint": hint_text, "is_exact": False
        }

    def give_up(self):
        self.gave_up = True
        return {
            "result": "give_up", "target": self.target,
            "attempts": len(self.history),
            "history": sorted(self.history, key=lambda x: -x["score"]),
            "message": f"😅 答案是「{self.target}」！下次加油！"
        }


def pick_word():
    entry = random.choice(WORD_POOL)
    target_cache['emb'] = model.encode(entry["word"], convert_to_tensor=True)
    return entry


# ─── 前端 HTML ───────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🔮 词语温度计 - 猜词游戏</title>
<style>
  :root {
    --bg: #eef5ff;
    --bg-gradient: linear-gradient(135deg, #eef5ff 0%, #dce8f8 100%);
    --card: #ffffff;
    --card-shadow: 0 2px 16px rgba(22,119,255,0.08);
    --card-shadow-hover: 0 4px 24px rgba(22,119,255,0.12);
    --text: #1f1f1f;
    --text-secondary: #606266;
    --text-muted: #8c8c8c;
    --primary: #1677ff;
    --primary-hover: #409eff;
    --primary-active: #0958d9;
    --primary-bg: #e6f4ff;
    --border: #dcdfe6;
    --border-focus: #1677ff;
    --danger: #e05050;
    --danger-bg: #fff1f0;
    --success: #52c41a;
    --success-bg: #f6ffed;
    --cold: #4a90d9;
    --cool: #6aafe0;
    --warm: #e8a838;
    --hot: #e08050;
    --win: #52c41a;
    --radius: 10px;
    --radius-sm: 8px;
    --radius-lg: 16px;
    --font: "PingFang SC","Microsoft YaHei","Helvetica Neue",Arial,sans-serif;
    --transition: 0.2s ease;
  }
  *{margin:0;padding:0;box-sizing:border-box}
  body{
    font-family: var(--font);
    background: var(--bg-gradient);
    color: var(--text);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 24px 16px;
  }
  .container{max-width:640px;width:100%;margin:0 auto}

  /* Header */
  header{text-align:center;padding:24px 0 20px;position:relative}
  header h1{
    font-size:1.75rem;
    font-weight:700;
    color: var(--primary);
    margin-bottom:8px;
    letter-spacing:2px;
    display:flex;
    align-items:center;
    justify-content:center;
    gap:8px;
    cursor:pointer;
    user-select:none;
    transition:color .2s;
  }
  header h1:hover{color:var(--primary-hover)}
  header .sub{
    display:inline-flex;
    align-items:center;
    gap:6px;
    font-size:.8rem;
    color:var(--text-muted);
    cursor:pointer;
    padding:4px 12px;
    border-radius:20px;
    background:var(--primary-bg);
    transition:all .2s;
    border:none;
  }
  header .sub:hover{background:#d6e8ff;color:var(--primary)}
  header .sub .arrow{transition:transform .3s;display:inline-block}
  header .sub .arrow.open{transform:rotate(180deg)}

  /* Rules panel */
  .rules-panel{
    max-height:0;
    overflow:hidden;
    transition:max-height .4s ease,margin .3s ease,opacity .3s ease;
    opacity:0;
    margin:0;
  }
  .rules-panel.open{
    max-height:600px;
    opacity:1;
    margin:12px 0 4px;
  }
  .rules-card{
    background:var(--card);
    border-radius:var(--radius);
    padding:18px 20px;
    box-shadow:var(--card-shadow);
    text-align:left;
  }
  .rules-card h3{
    font-size:.9rem;
    color:var(--primary);
    margin-bottom:10px;
    display:flex;
    align-items:center;
    gap:6px;
  }
  .rules-card ul{
    list-style:none;
    padding:0;
    display:flex;
    flex-direction:column;
    gap:7px;
  }
  .rules-card ul li{
    font-size:.85rem;
    color:var(--text-secondary);
    padding-left:20px;
    position:relative;
    line-height:1.5;
  }
  .rules-card ul li::before{
    content:"";
    position:absolute;
    left:4px;
    top:7px;
    width:6px;
    height:6px;
    border-radius:50%;
    background:var(--primary);
    opacity:.5;
  }

  /* Game card */
  .game-card{
    background:var(--card);
    border-radius:var(--radius-lg);
    padding:28px;
    box-shadow:var(--card-shadow);
    transition:box-shadow .3s;
  }
  .target-info{text-align:center;margin-bottom:18px}
  .target-info .length-hint{
    color:var(--text-muted);
    font-size:.9rem;
    background:var(--primary-bg);
    display:inline-block;
    padding:4px 16px;
    border-radius:20px;
  }

  /* Guess form */
  .guess-form{display:flex;gap:8px;margin-bottom:14px}
  .guess-form input{
    flex:1;
    padding:11px 16px;
    border:1.5px solid var(--border);
    border-radius:var(--radius-sm);
    background:var(--card);
    color:var(--text);
    font-size:1.05rem;
    outline:none;
    transition:border-color .2s,box-shadow .2s;
    font-family:var(--font);
  }
  .guess-form input::placeholder{color:#bbb}
  .guess-form input:focus{
    border-color:var(--border-focus);
    box-shadow:0 0 0 3px rgba(22,119,255,.12);
  }
  .guess-form button{
    padding:11px 28px;
    border:none;
    border-radius:var(--radius-sm);
    background:var(--primary);
    color:#fff;
    font-size:1rem;
    font-weight:600;
    cursor:pointer;
    transition:background .2s,transform .1s;
    font-family:var(--font);
    white-space:nowrap;
  }
  .guess-form button:hover{background:var(--primary-hover)}
  .guess-form button:active{transform:scale(.97);background:var(--primary-active)}
  .guess-form button:disabled{opacity:.45;cursor:not-allowed;transform:none}

  /* Action row */
  .action-row{display:flex;gap:8px;margin-bottom:14px}
  .action-row button{
    flex:1;
    padding:9px 10px;
    border:1.5px solid var(--border);
    border-radius:var(--radius-sm);
    background:var(--card);
    color:var(--text-secondary);
    font-size:.85rem;
    cursor:pointer;
    transition:all .2s;
    font-family:var(--font);
  }
  .action-row .give-up-btn:hover{
    background:var(--danger-bg);
    border-color:var(--danger);
    color:var(--danger);
  }
  .action-row .new-game-btn:hover{
    background:var(--primary-bg);
    border-color:var(--primary);
    color:var(--primary);
  }

  /* Thermometer */
  .thermometer-wrap{margin:14px 0;text-align:center}
  .thermometer-label{font-size:.8rem;color:var(--text-muted);margin-bottom:6px}
  .thermometer-track{
    height:10px;
    background:#f0f0f0;
    border-radius:6px;
    overflow:hidden;
    position:relative;
    box-shadow:inset 0 1px 3px rgba(0,0,0,.04);
  }
  .thermometer-fill{
    height:100%;
    border-radius:6px;
    transition:width .5s cubic-bezier(.34,1.56,.64,1),background .4s;
    width:0%;
    position:relative;
  }
  .thermometer-fill::after{
    content:"";
    position:absolute;
    top:0;right:0;bottom:0;
    width:20px;
    background:linear-gradient(90deg,transparent,rgba(255,255,255,.3));
    border-radius:0 6px 6px 0;
  }
  .thermometer-text{
    margin-top:5px;
    font-size:1.2rem;
    font-weight:700;
    min-height:1.6rem;
    transition:color .3s;
  }

  /* Hint message */
  .hint-msg{
    text-align:center;
    padding:12px 16px;
    border-radius:var(--radius-sm);
    background:var(--primary-bg);
    margin-bottom:14px;
    font-size:.9rem;
    white-space:pre-line;
    min-height:44px;
    line-height:1.6;
    color:var(--text);
  }
  .hint-msg.init{background:linear-gradient(135deg,#e8f0fe,#dce8f8);border-left:3px solid var(--primary)}
  .hint-msg.win{background:var(--success-bg);color:var(--success);font-size:1rem}
  .hint-msg.give-up{background:var(--danger-bg);color:var(--danger);font-size:1rem}

  /* History */
  .history-title{
    font-size:.85rem;
    color:var(--text-muted);
    margin-bottom:8px;
    display:flex;
    align-items:center;
    gap:4px;
  }
  .history{
    max-height:340px;
    overflow-y:auto;
    display:flex;
    flex-direction:column;
    gap:5px;
  }
  .history::-webkit-scrollbar{width:4px}
  .history::-webkit-scrollbar-thumb{background:#d9d9d9;border-radius:2px}
  .guess-item{
    display:flex;
    align-items:center;
    justify-content:space-between;
    padding:8px 14px;
    border-radius:var(--radius-sm);
    background:#f8faff;
    font-size:.9rem;
    animation:slideIn .25s ease;
    border:1px solid transparent;
    transition:border-color .2s,background .2s;
  }
  .guess-item:hover{border-color:var(--primary-bg);background:#f0f6ff}
  .guess-item .word{font-weight:600;color:var(--text)}
  .guess-item .score{font-weight:700;font-size:.95rem;min-width:48px}
  .guess-item .badge{
    display:inline-block;
    padding:1px 10px;
    border-radius:20px;
    font-size:.7rem;
    font-weight:600;
    margin-left:6px;
    line-height:1.8;
  }
  .badge-cold{background:rgba(74,144,217,.12);color:#4a90d9}
  .badge-cool{background:rgba(106,175,224,.12);color:#6aafe0}
  .badge-warm{background:rgba(232,168,56,.12);color:#c48830}
  .badge-hot{background:rgba(224,80,80,.12);color:#c04040}
  .badge-win{background:rgba(82,196,26,.12);color:var(--win)}
  .rank-badge{
    color:var(--text-muted);
    font-size:.7rem;
    margin-right:10px;
    min-width:24px;
    display:inline-block;
    text-align:right;
    font-weight:500;
  }

  /* Footer */
  .footer{
    text-align:center;
    padding:24px 0 8px;
    color:var(--text-muted);
    font-size:.8rem;
    letter-spacing:1px;
  }

  /* Animations */
  @keyframes slideIn{
    from{opacity:0;transform:translateY(-6px)}
    to{opacity:1;transform:translateY(0)}
  }
  @keyframes pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.05)}}
  .pulse{animation:pulse .4s}

  /* Mobile */
  @media(max-width:500px){
    .game-card{padding:20px}
    .guess-form{flex-direction:column}
    .guess-form button{width:100%}
    .action-row button{font-size:.8rem}
  }
</style>
</head>
<body>
<div class="container">
<header>
  <h1 onclick="toggleRules()">🔮 词语温度计</h1>
  <button class="sub" onclick="toggleRules()" id="rulesToggle">
    📖 游戏规则 <span class="arrow" id="rulesArrow">▾</span>
  </button>
</header>

<div class="rules-panel" id="rulesPanel">
  <div class="rules-card">
    <h3>🎯 游戏规则</h3>
    <ul>
      <li>系统随机选择一个「目标词」，你需要猜出它是哪个词</li>
      <li>游戏开始时会给你一条<strong>初始提示</strong>——抽象但指向目标词的大致方向</li>
      <li>根据相似度高低判断你离目标词有多「近」</li>
      <li>猜错 5 次后会随机给出文字提示，每条不重复</li>
      <li>猜不出来可以点击「认输」查看答案</li>
      <li>祝你好运！🎮</li>
    </ul>
  </div>
</div>

<div class="game-card">
  <div class="target-info">
    <div class="length-hint" id="lengthHint">🎯 猜猜目标词是什么</div>
  </div>
  <div class="guess-form">
    <input type="text" id="guessInput" placeholder="输入一个词语..." maxlength="20" autofocus>
    <button id="guessBtn" onclick="makeGuess()">猜</button>
  </div>
  <div class="action-row">
    <button class="new-game-btn" onclick="newGame()">🔄 新一局</button>
    <button class="give-up-btn" id="giveUpBtn" onclick="giveUp()">🏳️ 认输</button>
  </div>
  <div class="thermometer-wrap">
    <div class="thermometer-label">📊 相似度</div>
    <div class="thermometer-track">
      <div class="thermometer-fill" id="thermometer"></div>
    </div>
    <div class="thermometer-text" id="thermoText">—</div>
  </div>
  <div class="hint-msg" id="hintMsg">输入词语开始游戏 🎮</div>
  <div class="history-title" id="historyTitle">📋 猜测记录</div>
  <div class="history" id="historyList">
    <div style="color:var(--text-muted);text-align:center;padding:20px;font-size:.85rem">还没有猜测记录</div>
  </div>
</div>

<div class="footer">author: HomeSafe</div>
</div>

<script>
let gameId = null, isWon = false, isLost = false, rulesOpen = false;

function getScoreColor(s){
  if(s>=100)return '#52c41a';
  if(s>=80)return '#e05050';
  if(s>=60)return '#d4882b';
  if(s>=40)return '#e8a838';
  if(s>=20)return '#6aafe0';
  return '#4a90d9';
}
function getBadge(s){
  if(s>=100)return 'win';
  if(s>=80)return 'hot';
  if(s>=60)return 'warm';
  if(s>=40)return 'cool';
  return 'cold';
}
function badgeLabel(s){
  if(s>=100)return '✓命中';
  if(s>=80)return '🔥热';
  if(s>=60)return '🌤温';
  if(s>=40)return '🌥凉';
  return '🥶冷';
}
function translateTemp(s){
  if(s>=80)return '非常接近！';
  if(s>=60)return '很近了！';
  if(s>=40)return '有点感觉了';
  if(s>=20)return '完全不对';
  return '差得远！';
}

function toggleRules(){
  rulesOpen=!rulesOpen;
  document.getElementById('rulesPanel').className='rules-panel'+(rulesOpen?' open':'');
  document.getElementById('rulesArrow').className='arrow'+(rulesOpen?' open':'');
}

function updateThermometer(score){
  const fill=document.getElementById('thermometer');
  const text=document.getElementById('thermoText');
  fill.style.width=Math.min(score,100)+'%';
  const c=getScoreColor(score);
  fill.style.background=c;
  text.style.color=c;
  text.textContent=score>=100?'🎉 100% 猜中！':score+'% · '+translateTemp(score);
  text.classList.remove('pulse');
  void text.offsetWidth;
  text.classList.add('pulse');
}

function renderHistory(history){
  const list=document.getElementById('historyList');
  if(!history||history.length===0){
    list.innerHTML='<div style="color:var(--text-muted);text-align:center;padding:20px;font-size:.85rem">还没有猜测记录</div>';
    document.getElementById('historyTitle').textContent='📋 猜测记录';
    return;
  }
  let html='';
  history.forEach((item,i)=>{
    const b=getBadge(item.score),c=getScoreColor(item.score);
    html+=`<div class="guess-item">
      <span><span class="rank-badge">#${i+1}</span><span class="word">${item.word}</span></span>
      <span><span class="score" style="color:${c}">${item.score}%</span>
      <span class="badge badge-${b}">${badgeLabel(item.score)}</span></span>
    </div>`;
  });
  list.innerHTML=html;
  document.getElementById('historyTitle').textContent=`📋 猜测记录（共 ${history.length} 次）`;
}

function showHint(msg,type){
  const el=document.getElementById('hintMsg');
  el.textContent=msg||'';
  el.className='hint-msg'+(type||'');
}

function setControls(disabled){
  document.getElementById('guessInput').disabled=disabled;
  document.getElementById('guessBtn').disabled=disabled;
}

async function makeGuess(){
  const input=document.getElementById('guessInput'),btn=document.getElementById('guessBtn');
  const word=input.value.trim();
  if(!word||isWon||isLost)return;
  btn.disabled=true;btn.textContent='⋯';
  try{
    const resp=await fetch('/guess',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({word,game_id:gameId})});
    const data=await resp.json();
    if(data.error){showHint(data.error,false);return;}
    if(!gameId&&data.game_id)gameId=data.game_id;
    updateThermometer(data.score);
    renderHistory(data.history);
    if(data.result==='win'){
      isWon=true;showHint(data.message,'win');
      document.getElementById('lengthHint').textContent=`🎉 答案：${data.target}`;
      setControls(true);
    }else{
      showHint(data.hint||`相似度 ${data.score}%`,false);
      input.value='';input.focus();
    }
  }catch(e){showHint('⚠️ 网络错误，请重试',false)}
  finally{btn.disabled=false;btn.textContent='猜'}
}

async function giveUp(){
  if(isWon||isLost)return;
  try{
    const resp=await fetch('/give_up',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({game_id:gameId})});
    const data=await resp.json();
    isLost=true;
    showHint(data.message,'give-up');
    document.getElementById('lengthHint').textContent=`😅 答案是：${data.target}`;
    renderHistory(data.history);
    setControls(true);
  }catch(e){showHint('⚠️ 网络错误',false)}
}

async function newGame(){
  try{
    const resp=await fetch('/new_game',{method:'POST'});
    const data=await resp.json();
    gameId=data.game_id;isWon=false;isLost=false;
    document.getElementById('guessInput').value='';
    setControls(false);
    document.getElementById('thermometer').style.width='0%';
    document.getElementById('thermoText').textContent='—';document.getElementById('thermoText').style.color='';
    showHint('💡 初始提示：' + (data.initial_hint||'猜猜目标词是什么'),'init');
    document.getElementById('lengthHint').textContent='🎯 猜猜目标词是什么';
    renderHistory([]);
    document.getElementById('guessInput').focus();
  }catch(e){showHint('⚠️ 网络错误',false)}
}

document.addEventListener('DOMContentLoaded',()=>{
  document.getElementById('guessInput').addEventListener('keydown',e=>{if(e.key==='Enter')makeGuess();});
  newGame();
});
</script>
</body>
</html>"""


# ─── API 路由 ────────────────────────────────────────────

GAMES = {}
next_id = 1


@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/new_game', methods=['POST'])
def new_game():
    global next_id
    gid = next_id
    next_id += 1
    GAMES[gid] = Game(pick_word())
    return jsonify({"game_id": gid, "initial_hint": GAMES[gid].hints[0]})


@app.route('/guess', methods=['POST'])
def guess():
    data = request.get_json()
    if not data or not data.get('word', '').strip() or not data.get('game_id'):
        return jsonify({"error": "参数无效"}), 400
    game = GAMES.get(data['game_id'])
    if not game:
        return jsonify({"error": "游戏不存在"}), 400
    result = game.guess(data['word'])
    result['game_id'] = data['game_id']
    return jsonify(result)


@app.route('/give_up', methods=['POST'])
def give_up():
    data = request.get_json()
    if not data or not data.get('game_id'):
        return jsonify({"error": "参数无效"}), 400
    game = GAMES.get(data['game_id'])
    if not game:
        return jsonify({"error": "游戏不存在"}), 400
    result = game.give_up()
    result['game_id'] = data['game_id']
    return jsonify(result)


def get_ip():
    """获取本机局域网 IP 地址。"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(1)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == '__main__':
    port = cfg["port"]
    host = cfg["host"]
    local_ip = get_ip()
    print(f"\n{'='*50}")
    print(f"  🔮 词语温度计 v3 - Word Guess Game")
    print(f"{'='*50}")
    print(f"  🌐 本地访问:  http://127.0.0.1:{port}")
    print(f"  🌐 局域网访问: http://{local_ip}:{port}")
    print(f"  📝 端口配置:   {CONFIG_PATH}")
    print(f"  🤖 模型:       {cfg['model_name']}")
    print(f"  📦 下载源:     {cfg['download_source']}")
    print(f"{'='*50}\n")
    app.run(host=host, port=port, debug=cfg["debug"])
