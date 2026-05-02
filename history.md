# 🔮 词语温度计 - 项目变更记录

## 2026-05-02 - v3 重构

### 变更
- **新增 config.json**: 支持端口、host、debug、模型配置、下载源配置
- **ModelScope 支持**: 将 HuggingFace 下载替换为优先从 ModelScope（魔搭社区）下载
- **启动信息增强**: 启动时打印本机 IP、端口号、模型信息
- **新增 download_model.py**: 独立的模型下载工具，支持 modelscope/huggingface/auto 三种模式
- **敏感内容清理**: 替换了"彩虹"词条中涉及明星粉丝的提示
- **删除 test_tunnel.py**: 移除含硬编码隧道 URL 的测试文件
- **配置化**: 所有可变内容（端口等）均从 config.json 读取
- **新增**: .gitignore, requirements.txt, README.md, history.md
- **Caddyfile**: 增加注释，提示端口需同步 config.json

### 原版 (v2)
- BERT 猜词游戏，使用 Flask + Sentence-BERT（paraphrase-multilingual-MiniLM-L12-v2）
- 300+ 词库, 趣味提示, 温度反馈动画, 移动端适配
- 通过 Caddy 反向代理 + 域名 wordgaming.260428.shop 对外服务
