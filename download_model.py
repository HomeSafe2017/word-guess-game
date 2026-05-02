#!/usr/bin/env python3
"""下载模型：优先从 ModelScope (魔搭社区) 下载，失败则回退到 HuggingFace。"""

import os, sys, argparse

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
CACHE_DIR = os.path.join(os.path.dirname(__file__), "models")


def download_from_modelscope(model_name: str, cache_dir: str) -> str:
    """从 ModelScope 下载 sentence-transformers 模型。"""
    from modelscope.hub.snapshot_download import snapshot_download

    ms_path = f"sentence-transformers/{model_name}"
    print(f"[ModelScope] 正在下载 {ms_path} → {cache_dir} ...")
    model_dir = snapshot_download(ms_path, cache_dir=cache_dir)
    print(f"[ModelScope] ✓ 下载完成: {model_dir}")
    return model_dir


def download_from_huggingface(model_name: str, cache_dir: str) -> str:
    """从 HuggingFace Hub 下载。"""
    from sentence_transformers import SentenceTransformer

    print(f"[HuggingFace] 正在下载 {model_name} → {cache_dir} ...")
    model = SentenceTransformer(model_name, cache_folder=cache_dir)
    save_path = os.path.join(cache_dir, model_name.replace("/", "_"))
    model.save(save_path)
    print(f"[HuggingFace] ✓ 下载完成: {save_path}")
    return save_path


def main():
    parser = argparse.ArgumentParser(description="下载词语温度计模型")
    parser.add_argument("--source", choices=["modelscope", "huggingface", "auto"],
                        default="auto", help="下载源 (默认 auto: 优先 modelscope)")
    parser.add_argument("--model", default=MODEL_NAME, help=f"模型名称 (默认 {MODEL_NAME})")
    parser.add_argument("--cache", default=CACHE_DIR, help=f"缓存目录 (默认 {CACHE_DIR})")
    args = parser.parse_args()

    os.makedirs(args.cache, exist_ok=True)

    sources = []
    if args.source == "auto":
        sources = ["modelscope", "huggingface"]
    elif args.source == "modelscope":
        sources = ["modelscope"]
    else:
        sources = ["huggingface"]

    for src in sources:
        try:
            if src == "modelscope":
                download_from_modelscope(args.model, args.cache)
            else:
                download_from_huggingface(args.model, args.cache)
            print("\n✅ 模型下载成功！")
            return
        except Exception as e:
            print(f"  ❌ {src} 下载失败: {e}")
            continue

    print("\n❌ 所有下载源均失败，请检查网络连接。")
    sys.exit(1)


if __name__ == "__main__":
    main()
