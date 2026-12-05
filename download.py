#!/usr/bin/env python3
"""
Download a Hugging Face model into models/<owner>/<model>/.
Usage:
    python download.py Qwen/Qwen4-35B-A3B
    python download.py some/repo --include "*.safetensors,*.json"
The token is read from the HF_TOKEN environment variable.
"""
import os
import re
import sys
import fnmatch
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vllm_common import MODELS_DIR, open_permissions, open_parents  # noqa: E402

REPO_RE = r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*"
IGNORE = ["*.gguf", "*.pth", "*.pt", "*.ckpt", "*.h5", "*.msgpack", "*.onnx", "*.onnx.data", "*.tflite",
          "original/*", "consolidated*", "*.mlmodel", "coreml/*", "onnx/*"]


def fail(msg):
    print(f"❌ {msg}", flush=True)
    sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("--include", default="", help="only these files, comma separated")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    repo = a.repo.strip()
    m = re.match(r"^https?://(?:www\.)?huggingface\.co/([^/]+/[^/?#]+)", repo)
    if m:
        repo = m.group(1)
    if not re.fullmatch(REPO_RE, repo) or ".." in repo:
        fail(f"repo 格式錯誤：{a.repo!r}（應該像 Qwen/Qwen4-35B-A3B）")

    from huggingface_hub import HfApi, snapshot_download
    token = os.environ.get("HF_TOKEN") or None
    try:
        info = HfApi(token=token).model_info(repo, files_metadata=True)
    except Exception as e:
        fail(f"查不到模型資訊（{type(e).__name__}: {e}）\n   可能原因：名稱打錯、需要 token、需要先到網頁上同意授權條款，或連不到 huggingface.co。")

    siblings = [(s.rfilename, s.size or 0) for s in (info.siblings or [])]
    names = [f for f, _ in siblings]
    if any(f.endswith(".gguf") for f in names) and not any(f.endswith(".safetensors") for f in names):
        fail("這是 GGUF repo。vLLM 請用 safetensors 格式（GPTQ / AWQ / AutoRound / FP8 / BF16），GGUF 請用 llama.cpp 容器。")
    if any(f.endswith(".onnx") or f.endswith(".onnx.data") for f in names) and not any(f.endswith(".safetensors") for f in names):
        fail("這是 ONNX 格式的模型，vLLM 不能載入。")

    allow = [x.strip() for x in a.include.split(",") if x.strip()] or None
    ignore = list(IGNORE)
    if any(f.endswith(".safetensors") for f in names):
        ignore.append("*.bin")
    files = [(f, s) for f, s in siblings if not any(fnmatch.fnmatch(f, x) for x in ignore)
             and (allow is None or any(fnmatch.fnmatch(f, x) for x in allow))]

    target = os.path.join(MODELS_DIR, *repo.split("/"))
    print(f"系統訊息：{repo} -> {target}", flush=True)
    if os.path.exists(target) and not a.resume:
        fail(f"目標資料夾已存在：{target}\n   要補完請勾選「繼續下載」。")

    total = sum(s for _, s in files)
    print(f"PROGRESS_TOTAL {total}", flush=True)
    print(f"系統訊息：共 {len(files)} 個檔案，約 {total / 1024 ** 3:.2f} GB", flush=True)
    os.makedirs(target, exist_ok=True)
    try:
        snapshot_download(repo_id=repo, local_dir=target, token=token, allow_patterns=allow,
                          ignore_patterns=ignore, max_workers=8)
    except KeyboardInterrupt:
        fail("使用者中斷下載。下次勾選「繼續下載」可以接著補完。")
    except Exception as e:
        fail(f"下載失敗（{type(e).__name__}: {e}）")
    finally:
        open_permissions(target)
        open_parents(target, MODELS_DIR)
    # Partial files left behind by interrupted attempts are no longer needed
    leftovers = 0
    for dirpath, _, names in os.walk(os.path.join(target, ".cache", "huggingface", "download")):
        for n in names:
            if n.endswith(".incomplete"):
                p = os.path.join(dirpath, n)
                leftovers += os.path.getsize(p)
                os.remove(p)
    if leftovers:
        print(f"系統訊息：清掉中斷下載留下的暫存檔 {leftovers / 1024 ** 3:.2f} GB", flush=True)
    print(f"✅ 下載完成：{target}", flush=True)


if __name__ == "__main__":
    main()
