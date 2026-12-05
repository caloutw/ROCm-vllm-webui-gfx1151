"""
Paths, model scanning and permission helpers for the vLLM web UI. Must not import heavy packages.

Workspace (WORKSPACE_ROOT, default /root/workspace):
    models/<owner>/<model>/     Hugging Face models (safetensors, any vLLM-supported quantization)
    jobs/                       vLLM logs
    serve.json                  last serving settings (used for auto-start)
"""
import os
import json

ROOT = os.path.abspath(os.environ.get("WORKSPACE_ROOT") or "/root/workspace")
MODELS_DIR = os.path.join(ROOT, "models")
JOBS_DIR = os.path.join(ROOT, "jobs")
SKIP_DIRS = {".cache", ".hf_home", "__pycache__"}


def folder_size(path):
    total = 0
    for cur, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d != ".cache"]
        for f in files:
            try:
                total += os.path.getsize(os.path.join(cur, f))
            except OSError:
                pass
    return total


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _quant(cfg):
    q = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config")
    if not q:
        return None
    method = q.get("quant_method") or q.get("format") or "?"
    bits = q.get("bits") or q.get("w_bit")
    if not bits and isinstance(q.get("config_groups"), dict):
        for g in q["config_groups"].values():
            bits = (g.get("weights") or {}).get("num_bits")
            if bits:
                break
    if q.get("quant_method") == "fp8" or "fp8" in str(q.get("fmt", "")).lower():
        bits = 8
    return f"{method}{'-' + str(bits) + 'bit' if bits else ''}"


def _incomplete(path):
    dl = os.path.join(path, ".cache", "huggingface", "download")
    if not os.path.isdir(dl):
        return False
    for cur, _, files in os.walk(dl):
        if any(f.endswith(".incomplete") for f in files):
            return True
    return False


def model_info(path):
    cfg = read_json(os.path.join(path, "config.json")) or {}
    text = cfg.get("text_config") or {}
    files = os.listdir(path)
    st = os.stat(path)
    return {
        "path": os.path.relpath(path, MODELS_DIR),
        "arch": ", ".join(cfg.get("architectures") or []) or None,
        "model_type": cfg.get("model_type"),
        "dtype": cfg.get("torch_dtype") or cfg.get("dtype") or text.get("torch_dtype") or text.get("dtype"),
        "quant": _quant(cfg),
        "vision": cfg.get("vision_config") is not None,
        "max_len": text.get("max_position_embeddings") or cfg.get("max_position_embeddings"),
        "has_weights": any(f.endswith(".safetensors") or f.endswith(".bin") for f in files),
        "incomplete": _incomplete(path),
        "size": folder_size(path),
        "mtime": st.st_mtime,
    }


def list_models():
    """Every folder under models/ that has a config.json (up to 3 levels deep)."""
    out = []
    if not os.path.isdir(MODELS_DIR):
        return out
    for cur, dirs, files in os.walk(MODELS_DIR):
        depth = os.path.relpath(cur, MODELS_DIR).count(os.sep) + (cur != MODELS_DIR)
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        if cur != MODELS_DIR and "config.json" in files:
            out.append(model_info(cur))
            dirs[:] = []
        elif depth >= 3:
            dirs[:] = []
    return out


def model_path(rel):
    """models/<rel> as an absolute path, or None if it is not a model folder (or escapes models/)."""
    if not rel:
        return None
    p = os.path.abspath(os.path.join(MODELS_DIR, rel))
    if not p.startswith(MODELS_DIR + os.sep) or not os.path.isfile(os.path.join(p, "config.json")):
        return None
    return p


# ------------------------------------------
# Permissions: files are world-writable and owned by PUID/PGID, so the host user can manage them
# ------------------------------------------
def _owner():
    try:
        uid = int(os.environ.get("PUID") or -1)
        gid = int(os.environ.get("PGID") or -1)
    except ValueError:
        return -1, -1
    return uid, gid


def _fix_one(path, is_dir, uid, gid):
    try:
        if os.path.islink(path):
            return
        os.chmod(path, 0o777 if is_dir else 0o666)
        if uid >= 0 or gid >= 0:
            os.chown(path, uid, gid)
    except OSError:
        pass


def open_permissions(path):
    if not path or not os.path.exists(path):
        return
    uid, gid = _owner()
    if os.path.isfile(path):
        _fix_one(path, False, uid, gid)
        return
    _fix_one(path, True, uid, gid)
    for cur, dirs, files in os.walk(path):
        for d in dirs:
            _fix_one(os.path.join(cur, d), True, uid, gid)
        for f in files:
            _fix_one(os.path.join(cur, f), False, uid, gid)


def open_parents(path, stop):
    uid, gid = _owner()
    stop = os.path.abspath(stop)
    cur = os.path.dirname(os.path.abspath(path))
    while cur.startswith(stop + os.sep):
        _fix_one(cur, True, uid, gid)
        cur = os.path.dirname(cur)
