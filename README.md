# 🔮 词语温度计 - Word Guess Game

基于 BERT 语义相似度的中文猜词游戏。系统随机选择一个目标词，你通过输入词语试探，AI 会告诉你"有多接近"——冷❄️、凉🌥、温🌤、热🔥、命中🎯。

## 特性

- **300+ 中文词库**：涵盖自然、动物、情感、食物、物品、地点、抽象、颜色 8 大类，每词配 3-6 条趣味提示
- **语义温度计**：基于 Sentence-BERT 计算余弦相似度，实时反馈"冷/凉/温/热/命中"
- **动态提示系统**：猜错 5-8 次后随机发放不重复文字提示
- **认输功能**：猜不出时可查看答案
- **移动端适配**：响应式设计，手机/平板均可使用
- **国内优先**：支持从 ModelScope（魔搭社区）自动下载模型，无需翻墙

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型

首次运行会自动从 ModelScope 下载模型（约 470MB），也可手动下载：

```bash
# 从 ModelScope 下载（推荐，国内速度快）
python download_model.py --source modelscope

# 或从 HuggingFace 下载
python download_model.py --source huggingface
```

### 3. 启动服务

```bash
python app.py
```

看到以下输出即启动成功：

```
==================================================
  🔮 词语温度计 v3 - Word Guess Game
==================================================
  🌐 本地访问:  http://127.0.0.1:5000
  🌐 局域网访问: http://192.168.x.x:5000
  📝 端口配置:   config.json
  🤖 模型:       paraphrase-multilingual-MiniLM-L12-v2
  📦 下载源:     modelscope
==================================================
```

### 4. 打开浏览器

访问 `http://127.0.0.1:5000` 开始游戏！

## 配置

所有配置在 `config.json` 中修改：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `port` | 服务端口 | `5000` |
| `host` | 监听地址 | `0.0.0.0` |
| `debug` | Flask 调试模式 | `false` |
| `model_name` | 模型名称 | `paraphrase-multilingual-MiniLM-L12-v2` |
| `model_cache_dir` | 模型缓存目录 | `models` |
| `download_source` | 下载源 (`modelscope`/`huggingface`/`auto`) | `modelscope` |

## 技术架构

```
┌──────────────────────────────────────────────────┐
│              用户浏览器 (HTML/CSS/JS)               │
│        猜词 → 温度计动画 + 提示 + 历史记录            │
└─────────────────────┬────────────────────────────┘
                      │ POST /guess, /new_game, /give_up
                      ▼
┌──────────────────────────────────────────────────┐
│              Flask API (Python)                    │
│         路由分发 + 游戏状态管理 (Game 类)            │
└─────────────────────┬────────────────────────────┘
                      │  encode() /  cos_sim()
                      ▼
┌──────────────────────────────────────────────────┐
│        Sentence-BERT (多语言 MiniLM-L12-v2)        │
│      paraphrase-multilingual-MiniLM-L12-v2        │
└──────────────────────────────────────────────────┘
```

游戏逻辑：
1. 系统从词库中随机选词 → 创建 `Game` 实例 → 预计算目标词向量
2. 用户猜词 → 计算猜测词向量 → 余弦相似度 → 映射为温度分数
3. 猜错达阈值 → 从词条 hint 列表中随机发一条（不重复）
4. 猜中或认输 → 游戏结束

## 部署（Nginx/Caddy 反向代理）

本项目附带 Caddyfile 示例：

```
wordgaming.260428.shop {
    reverse_proxy localhost:5000
}
```

修改 `Caddyfile` 中的端口以匹配 `config.json` 中的配置。

## 文件结构

```
word-guess-game/
├── app.py             # 主程序（Flask + 前端 + 游戏逻辑）
├── config.json        # 配置文件（端口、模型、下载源等）
├── download_model.py  # 模型下载工具
├── requirements.txt   # Python 依赖
├── Caddyfile          # Caddy 反向代理配置示例
├── .gitignore
├── README.md
└── history.md         # 项目变更记录
```

## 敏感内容审核

本项目词库为趣味问答设计，内容已进行审核：
- ✅ 无政治敏感内容
- ✅ 无违法违规内容
- ✅ 无个人信息
- ✅ 无恶意代码
- ✅ 无硬编码密钥/密码

## License

MIT
