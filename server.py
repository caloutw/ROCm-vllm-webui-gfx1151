#!/usr/bin/env python3
"""
vLLM web UI (FastAPI).
  1. Dashboard: live requests (running / waiting), tokens/s, KV cache, latency, GPU memory
  2. Models: local models, load into vLLM, delete, download from Hugging Face
  3. Serving: start / stop / restart vLLM with its settings, log
  4. Chat test: proxied to vLLM's OpenAI-compatible API
One vLLM process and one download at a time.
"""
import os
import re
import sys
import json
import glob
import time
import shlex
import shutil
import signal
import secrets
import threading
import subprocess
from collections import deque
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from starlette.background import BackgroundTask
from fastapi.staticfiles import StaticFiles

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
from vllm_common import (ROOT, MODELS_DIR, JOBS_DIR, list_models, model_path, folder_size,  # noqa: E402
                         read_json, open_permissions)

PASSWORD = os.environ.get("password") or ""
VLLM_PORT = int(os.environ.get("vllm_port") or 8090)
VLLM_API_KEY = os.environ.get("vllm_api_key") or ""
# Origins allowed to call the API from a browser (vLLM allows none by default)
CORS_ORIGINS = [o.strip() for o in os.environ.get("cors_origins", "*").split(",") if o.strip()]
SERVE_CFG = os.path.join(ROOT, "serve.json")
DOWNLOAD_SCRIPT = os.path.join(APP_DIR, "download.py")
NAME_RE = r"[A-Za-z0-9._:/-]+"
ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

for d in (MODELS_DIR, JOBS_DIR):
    os.makedirs(d, exist_ok=True)

@asynccontextmanager
async def lifespan(_app):
    autostart()
    yield
    shutdown()


app = FastAPI(title="vLLM gfx1151", lifespan=lifespan)
LOCK = threading.Lock()


def err(status, msg, **extra):
    raise HTTPException(status_code=status, detail={"message": msg, **extra})


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content=detail, headers=getattr(exc, "headers", None))


@app.middleware("http")
async def basic_auth(request: Request, call_next):
    # Only the console asks for the password; the API under /v1 uses vllm_api_key
    if PASSWORD and (request.url.path == "/admin" or request.url.path.startswith("/admin/")):
        import base64
        ok = False
        header = request.headers.get("authorization", "")
        if header.lower().startswith("basic "):
            try:
                _, _, pw = base64.b64decode(header[6:]).decode("utf-8").partition(":")
                ok = secrets.compare_digest(pw, PASSWORD)
            except Exception:
                ok = False
        if not ok:
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="vLLM"'})
    return await call_next(request)


def alive(proc):
    return proc is not None and proc.poll() is None


def vllm_headers():
    return {"Authorization": f"Bearer {VLLM_API_KEY}"} if VLLM_API_KEY else {}


# ==========================================
# Versions and parser lists (read once from the installed vLLM, in a subprocess: importing vLLM is slow)
# ==========================================
INFO = {"loaded": False}


def _load_info():
    code = r"""
import json, importlib.metadata as md
out = {}
for p in ("vllm", "torch", "transformers", "triton", "pytorch-triton-rocm"):
    try: out[p] = md.version(p)
    except Exception: pass
try:
    from vllm.reasoning import ReasoningParserManager as R
    out["reasoning_parsers"] = sorted(getattr(R, "reasoning_parsers", None) or getattr(R, "lazy_parsers", {}) or [])
except Exception as e:
    out["reasoning_parsers"] = []
try:
    from vllm.tool_parsers import ToolParserManager as T
except Exception:
    try:
        from vllm.entrypoints.openai.tool_parsers import ToolParserManager as T
    except Exception:
        T = None
try:
    names = set(getattr(T, "tool_parsers", {}) or {}) | set(getattr(T, "lazy_parsers", {}) or {})
    out["tool_parsers"] = sorted(names)
except Exception:
    out["tool_parsers"] = []
print(json.dumps(out))
"""
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
        INFO.update(json.loads(r.stdout.strip().splitlines()[-1]))
    except Exception as e:
        INFO["error"] = str(e)
    INFO["loaded"] = True


threading.Thread(target=_load_info, daemon=True).start()


def gpu_memory():
    """amdgpu sysfs: VRAM (the BIOS carve-out) and GTT (system RAM the GPU can map)."""
    best = None
    for dev in glob.glob("/sys/class/drm/card*/device"):
        try:
            vals = {}
            for k in ("mem_info_vram_used", "mem_info_vram_total", "mem_info_gtt_used", "mem_info_gtt_total"):
                with open(os.path.join(dev, k)) as f:
                    vals[k] = int(f.read().strip())
        except OSError:
            continue
        if best is None or vals["mem_info_vram_total"] > best["mem_info_vram_total"]:
            best = vals
    if not best:
        return None
    return {"vram_used": best["mem_info_vram_used"], "vram_total": best["mem_info_vram_total"],
            "gtt_used": best["mem_info_gtt_used"], "gtt_total": best["mem_info_gtt_total"]}


@app.get("/admin/api/status")
def status():
    return {
        "root": ROOT,
        "versions": {k: INFO.get(k) for k in ("vllm", "torch", "transformers", "triton", "pytorch-triton-rocm") if INFO.get(k)},
        "vllm_port": VLLM_PORT,
        "api_key": bool(VLLM_API_KEY),
        "serving": SERVE["model"] if alive(SERVE["proc"]) else None,
        "served_name": (SERVE["cfg"] or {}).get("name") if alive(SERVE["proc"]) else None,
        "serving_ready": SERVE["ready"] if alive(SERVE["proc"]) else False,
        "downloading": DL["repo"] if alive(DL["proc"]) else None,
        "password": bool(PASSWORD),
        "gpu": gpu_memory(),
    }


# ==========================================
# vLLM process
# ==========================================
SERVE = {"proc": None, "model": None, "args": None, "log": deque(maxlen=3000), "started": None, "ready": False,
         "ready_at": None, "code": None, "cfg": None, "logfile": None}
SERVE_DEFAULTS = {
    "name": "",                 # --served-model-name (empty = folder name)
    "max_model_len": 32768,
    "gpu_memory_utilization": 0.85,
    "max_num_seqs": 16,
    "max_num_batched_tokens": 0,  # 0 = vLLM default
    "kv_cache_dtype": "auto",
    "reasoning_parser": "",
    "tool_parser": "",
    "mtp": 0,                   # MTP speculative tokens (0 = off)
    "enforce_eager": False,
    "prefix_caching": True,
    "trust_remote_code": False,
    "extra": "",
    "env": "",                  # KEY=VALUE per line, e.g. VLLM_ROCM_USE_AITER=0
    "autostart": False,
}


def _watch_server(proc, logfile):
    with open(logfile, "a", encoding="utf-8") as log:
        for line in proc.stdout:
            line = line.rstrip("\n")
            log.write(line + "\n")
            log.flush()
            SERVE["log"].append(line)
            if "Application startup complete" in line:
                SERVE["ready"] = True
                SERVE["ready_at"] = SERVE["ready_at"] or time.time()
    SERVE["code"] = proc.wait()
    SERVE["ready"] = False
    open_permissions(logfile)


def _parse_env(text):
    env = {}
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        k, sep, v = line.partition("=")
        k = k.strip()
        if not sep or not ENV_RE.match(k):
            err(400, f"環境變數格式錯誤：{raw!r}（每行一個 KEY=VALUE）")
        env[k] = v.strip()
    return env


def _has_ngram_tables(model_dir):
    cfg = read_json(os.path.join(model_dir, "config.json")) or {}
    for c in (cfg, cfg.get("text_config") or {}):
        if c.get("ple_layer_ids") or c.get("engram_layer_ids"):
            return True
    return False


def _build_args(cfg, model_dir):
    name = cfg["name"] or os.path.basename(model_dir)
    args = ["vllm", "serve", model_dir, "--host", "127.0.0.1",
            "--port", str(VLLM_PORT), "--served-model-name", name,
            "--max-model-len", str(cfg["max_model_len"]),
            "--gpu-memory-utilization", str(cfg["gpu_memory_utilization"]),
            "--max-num-seqs", str(cfg["max_num_seqs"])]
    if cfg["max_num_batched_tokens"]:
        args += ["--max-num-batched-tokens", str(cfg["max_num_batched_tokens"])]
    if cfg["kv_cache_dtype"] != "auto":
        args += ["--kv-cache-dtype", cfg["kv_cache_dtype"]]
    if cfg["reasoning_parser"]:
        args += ["--reasoning-parser", cfg["reasoning_parser"]]
    if cfg["tool_parser"]:
        args += ["--enable-auto-tool-choice", "--tool-call-parser", cfg["tool_parser"]]
    if cfg["mtp"]:
        args += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": cfg["mtp"]})]
    if cfg["enforce_eager"]:
        args.append("--enforce-eager")
    if not cfg["prefix_caching"]:
        args.append("--no-enable-prefix-caching")
    if cfg["trust_remote_code"]:
        args.append("--trust-remote-code")
    if VLLM_API_KEY:
        args += ["--api-key", VLLM_API_KEY]
    # gfx1151 (APU): the extensible KV cache reserves device virtual memory and then
    # fails to commit physical pages, so size the KV cache the classic way
    if CORS_ORIGINS and "--allowed-origins" not in cfg["extra"]:
        args += ["--allowed-origins", json.dumps(CORS_ORIGINS)]
    if "extensible-kv-cache" not in cfg["extra"]:
        args.append("--no-enable-extensible-kv-cache")
    # N-gram / PLE embedding tables (Qwen4 and others) default to pinned host memory,
    # but system RAM is small next to the GPU carve-out: keep them on the GPU
    if _has_ngram_tables(model_dir) and "--engram-config" not in cfg["extra"]:
        args += ["--engram-config", json.dumps({"cpu_offload": False})]
    if cfg["extra"]:
        try:
            args += shlex.split(cfg["extra"])
        except ValueError as e:
            err(400, f"額外參數格式錯誤：{e}")
    return args


def _start_server(cfg):
    model_dir = model_path(cfg["model"])
    if not model_dir:
        err(404, f"找不到 models/{cfg['model']}")
    args = _build_args(cfg, model_dir)
    env = {**os.environ, **_parse_env(cfg["env"]), "PYTHONUNBUFFERED": "1"}
    logfile = os.path.join(JOBS_DIR, time.strftime("%Y%m%d-%H%M%S") + "_vllm.log")
    shown = " ".join(shlex.quote(a) if a != VLLM_API_KEY else "***" for a in args)
    proc = subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, bufsize=1, start_new_session=True)
    SERVE["log"].clear()
    extra_env = [ln.strip() for ln in (cfg["env"] or "").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    for ln in extra_env:
        SERVE["log"].append(f"# env {ln}")
    SERVE["log"].append("$ " + shown)
    SERVE.update(proc=proc, model=cfg["model"], args=args, started=time.time(), ready=False, ready_at=None,
                 code=None, cfg=cfg, logfile=logfile)
    METRICS["history"].clear()
    METRICS["last"] = None
    threading.Thread(target=_watch_server, args=(proc, logfile), daemon=True).start()


def _stop_server(wait=30):
    proc = SERVE["proc"]
    if not alive(proc):
        return
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def _validate_serve(body):
    cfg = dict(SERVE_DEFAULTS)
    cfg.update({k: body[k] for k in SERVE_DEFAULTS if k in body})
    cfg["model"] = body.get("model") or ""
    try:
        for k in ("max_model_len", "max_num_seqs", "max_num_batched_tokens", "mtp"):
            cfg[k] = int(cfg[k] or 0)
        cfg["gpu_memory_utilization"] = float(cfg["gpu_memory_utilization"])
    except (TypeError, ValueError):
        err(400, "數值欄位格式錯誤")
    if cfg["max_model_len"] < 256:
        err(400, "上下文長度至少 256")
    if not 0.1 <= cfg["gpu_memory_utilization"] <= 0.98:
        err(400, "GPU 記憶體比例要在 0.1 ~ 0.98 之間")
    if not 1 <= cfg["max_num_seqs"] <= 1024:
        err(400, "同時處理數要在 1 ~ 1024 之間")
    if not 0 <= cfg["mtp"] <= 8:
        err(400, "MTP 預測 token 數要在 0 ~ 8 之間")
    if cfg["kv_cache_dtype"] not in ("auto", "fp8", "fp8_e4m3", "fp8_e5m2", "bfloat16"):
        err(400, "KV cache 格式不支援")
    for k in ("name", "reasoning_parser", "tool_parser"):
        cfg[k] = (cfg[k] or "").strip()
    if cfg["name"] and not re.fullmatch(NAME_RE, cfg["name"]):
        err(400, "對外名稱只能用英數字和 . _ : / -")
    for k in ("reasoning_parser", "tool_parser"):
        if cfg[k] and not re.fullmatch(r"[A-Za-z0-9._-]+", cfg[k]):
            err(400, f"{k} 格式錯誤")
    for k in ("enforce_eager", "prefix_caching", "trust_remote_code", "autostart"):
        cfg[k] = bool(cfg[k])
    _parse_env(cfg["env"])
    return cfg


def _check_ready():
    if alive(SERVE["proc"]) and not SERVE["ready"]:
        try:
            r = httpx.get(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=1)
            if r.status_code == 200:
                SERVE["ready"] = True
                SERVE["ready_at"] = SERVE["ready_at"] or time.time()
        except Exception:
            pass


@app.get("/admin/api/serve")
def serve_status(log: int = 400):
    _check_ready()
    saved = read_json(SERVE_CFG) or {}
    lines = list(SERVE["log"])[-max(0, min(log, 3000)):]
    return {"running": alive(SERVE["proc"]), "ready": SERVE["ready"] and alive(SERVE["proc"]),
            "model": SERVE["model"], "started": SERVE["started"], "ready_at": SERVE["ready_at"],
            "code": SERVE["code"], "cfg": SERVE["cfg"], "saved": saved, "defaults": SERVE_DEFAULTS,
            
            "parsers": {"reasoning": INFO.get("reasoning_parsers") or [], "tool": INFO.get("tool_parsers") or []},
            "log": "\n".join(lines)}


@app.post("/admin/api/serve")
async def start_serve(request: Request):
    cfg = _validate_serve(await request.json())
    with LOCK:
        _stop_server()
        _start_server(cfg)
        with open(SERVE_CFG, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        open_permissions(SERVE_CFG)
    return {"ok": True}


@app.post("/admin/api/serve/stop")
def stop_serve():
    with LOCK:
        if not alive(SERVE["proc"]):
            err(409, "vLLM 沒有在執行")
        _stop_server()
    return {"ok": True}


@app.post("/admin/api/chat")
async def chat(request: Request):
    """Proxy to vLLM's /v1/chat/completions (streaming)."""
    if not (alive(SERVE["proc"]) and SERVE["ready"]):
        err(409, "vLLM 還沒啟動或還在載入模型")
    body = await request.json()
    body["stream"] = True
    body["model"] = SERVE["cfg"]["name"] or os.path.basename(model_path(SERVE["model"]) or SERVE["model"])
    body.setdefault("stream_options", {"include_usage": True})
    url = f"http://127.0.0.1:{VLLM_PORT}/v1/chat/completions"

    async def gen():
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", url, json=body, headers=vllm_headers()) as r:
                    if r.status_code != 200:
                        text = (await r.aread()).decode("utf-8", "replace")
                        yield "data: " + json.dumps({"error": f"{r.status_code} {text[:800]}"}) + "\n\n"
                        return
                    async for chunk in r.aiter_raw():
                        yield chunk
        except Exception as e:
            yield "data: " + json.dumps({"error": str(e)}) + "\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


# ==========================================
# Metrics: poll vLLM's Prometheus endpoint, keep 30 minutes of history
# ==========================================
METRICS = {"history": deque(maxlen=900), "last": None, "raw": {}}
INTERVAL = 2.0
LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEInfNa]+)")


def parse_prom(text):
    out = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        name = m.group(1)
        out[name] = out.get(name, 0.0) + v
    return out


def pick(d, *names):
    for n in names:
        if n in d:
            return d[n]
    return None


def _metrics_loop():
    while True:
        time.sleep(INTERVAL)
        if not (alive(SERVE["proc"]) and SERVE["ready"]):
            continue
        try:
            r = httpx.get(f"http://127.0.0.1:{VLLM_PORT}/metrics", timeout=3, headers=vllm_headers())
            cur = parse_prom(r.text)
        except Exception:
            continue
        now = time.time()
        cur["_t"] = now
        prev = METRICS["last"]
        point = {
            "t": now,
            "running": pick(cur, "vllm:num_requests_running") or 0,
            "waiting": pick(cur, "vllm:num_requests_waiting") or 0,
            "kv": pick(cur, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
        }
        if prev:
            dt = now - prev["_t"]

            def rate(*names):
                a, b = pick(cur, *names), pick(prev, *names)
                return max(0.0, (a - b) / dt) if a is not None and b is not None and dt > 0 else None

            def avg(base):
                s1, c1 = cur.get(base + "_sum"), cur.get(base + "_count")
                s0, c0 = prev.get(base + "_sum"), prev.get(base + "_count")
                if None in (s1, c1, s0, c0) or c1 - c0 <= 0:
                    return None
                return (s1 - s0) / (c1 - c0)
            point.update(gen_tps=rate("vllm:generation_tokens_total"), prompt_tps=rate("vllm:prompt_tokens_total"),
                         req_rate=rate("vllm:request_success_total"),
                         ttft=avg("vllm:time_to_first_token_seconds"), e2e=avg("vllm:e2e_request_latency_seconds"),
                         tpot=avg("vllm:request_time_per_output_token_seconds") or avg("vllm:time_per_output_token_seconds"))
        METRICS["history"].append(point)
        METRICS["last"] = cur
        METRICS["raw"] = cur


threading.Thread(target=_metrics_loop, daemon=True).start()


@app.get("/admin/api/metrics")
def api_metrics(since: float = 0):
    cur = METRICS["raw"] if alive(SERVE["proc"]) and SERVE["ready"] else {}
    hist = [p for p in METRICS["history"] if p["t"] > since]
    totals = {
        "requests": pick(cur, "vllm:request_success_total"),
        "prompt_tokens": pick(cur, "vllm:prompt_tokens_total"),
        "gen_tokens": pick(cur, "vllm:generation_tokens_total"),
        "preemptions": pick(cur, "vllm:num_preemptions_total"),
        "prefix_hits": pick(cur, "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"),
        "prefix_queries": pick(cur, "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"),
        "spec_accepted": pick(cur, "vllm:spec_decode_num_accepted_tokens_total"),
        "spec_draft": pick(cur, "vllm:spec_decode_num_draft_tokens_total"),
        "ttft_sum": cur.get("vllm:time_to_first_token_seconds_sum"),
        "ttft_count": cur.get("vllm:time_to_first_token_seconds_count"),
        "e2e_sum": cur.get("vllm:e2e_request_latency_seconds_sum"),
        "e2e_count": cur.get("vllm:e2e_request_latency_seconds_count"),
    }
    return {"ready": bool(cur), "interval": INTERVAL, "history": hist, "totals": totals,
            "gpu": gpu_memory(), "serving": SERVE["model"] if alive(SERVE["proc"]) else None,
            "ready_at": SERVE["ready_at"], "cfg": SERVE["cfg"] if alive(SERVE["proc"]) else None}


# ==========================================
# Models
# ==========================================
@app.get("/admin/api/models")
def api_models():
    serving = SERVE["model"] if alive(SERVE["proc"]) else None
    dl_target = DL["target"] if alive(DL["proc"]) else None
    out = list_models()
    for m in out:
        m["serving"] = m["path"] == serving
        m["downloading"] = bool(dl_target) and os.path.join(MODELS_DIR, m["path"]) == dl_target
    if dl_target and not any(m["downloading"] for m in out) and os.path.isdir(dl_target):
        out.append({"path": os.path.relpath(dl_target, MODELS_DIR), "downloading": True, "incomplete": True,
                    "size": folder_size(dl_target), "serving": False})
    return out


def _rm_empty_parents(path, stop):
    parent = os.path.dirname(path)
    while parent != stop and parent.startswith(stop + os.sep):
        try:
            os.rmdir(parent)
        except OSError:
            break
        parent = os.path.dirname(parent)


@app.delete("/admin/api/models")
def delete_model(path: str):
    target = os.path.abspath(os.path.join(MODELS_DIR, path))
    if not target.startswith(MODELS_DIR + os.sep) or not os.path.isdir(target):
        err(404, f"找不到 models/{path}")
    if alive(SERVE["proc"]) and SERVE["model"] == path:
        err(409, "vLLM 正在使用這個模型，請先停止")
    if alive(DL["proc"]) and DL["target"] == target:
        err(409, "正在下載這個模型，請先停止下載")
    freed = folder_size(target)
    shutil.rmtree(target)
    _rm_empty_parents(target, MODELS_DIR)
    return {"ok": True, "freed": freed}


# ==========================================
# Download
# ==========================================
DL = {"proc": None, "log": [], "repo": None, "total": 0, "target": None, "status": "idle", "started": None,
      "code": None, "stopped": False, "base": 0}


def _watch_download(proc):
    for line in proc.stdout:
        line = line.rstrip("\n")
        if line.startswith("PROGRESS_TOTAL "):
            try:
                DL["total"] = int(line.split()[1])
            except ValueError:
                pass
            continue
        m = re.match(r"^系統訊息：\S+ -> (.+)$", line)
        if m:
            DL["target"] = m.group(1)
            DL["base"] = folder_size(DL["target"]) if os.path.isdir(DL["target"]) else 0
        for part in line.split("\r"):
            if part.strip():
                DL["log"].append(part)
        DL["log"] = DL["log"][-300:]
    DL["code"] = proc.wait()
    DL["status"] = "done" if DL["code"] == 0 else ("stopped" if DL["stopped"] else "failed")


@app.post("/admin/api/download")
async def start_download(request: Request):
    body = await request.json()
    repo = (body.get("repo") or "").strip()
    token = (body.get("token") or "").strip()
    include = (body.get("include") or "").strip()
    if not repo:
        err(400, "請輸入模型名稱，例如 Qwen/Qwen4-35B-A3B")
    with LOCK:
        if alive(DL["proc"]):
            err(409, f"正在下載 {DL['repo']}，請等它結束")
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        env.pop("HF_TOKEN", None)
        if token:
            env["HF_TOKEN"] = token   # only for this download subprocess; never saved or logged
        cmd = [sys.executable, "-u", DOWNLOAD_SCRIPT, repo] + (["--include", include] if include else []) + \
              (["--resume"] if body.get("resume") else [])
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, text=True, bufsize=1, start_new_session=True)
        DL.update(proc=proc, log=[], repo=repo, total=0, target=None, status="running", started=time.time(),
                  code=None, stopped=False, base=0)
        threading.Thread(target=_watch_download, args=(proc,), daemon=True).start()
    return {"ok": True}


@app.get("/admin/api/download")
def download_status():
    done = folder_size(DL["target"]) if DL["target"] and os.path.isdir(DL["target"]) else 0
    cache = os.path.join(DL["target"], ".cache") if DL["target"] else None
    if cache and os.path.isdir(cache):   # files still being written live in .cache/…/*.incomplete
        for cur, _, files in os.walk(cache):
            for f in files:
                if f.endswith(".incomplete"):
                    try:
                        done += os.path.getsize(os.path.join(cur, f))
                    except OSError:
                        pass
    return {"repo": DL["repo"], "status": DL["status"], "total": DL["total"], "done": done, "base": DL["base"],
            "started": DL["started"], "code": DL["code"], "log": "\n".join(DL["log"][-200:])}


@app.post("/admin/api/download/stop")
def stop_download():
    if not alive(DL["proc"]):
        err(409, "沒有下載在執行")
    DL["stopped"] = True
    os.killpg(DL["proc"].pid, signal.SIGINT)
    return {"ok": True}


# ==========================================
# Startup / shutdown
# ==========================================
def autostart():
    saved = read_json(SERVE_CFG)
    if saved and saved.get("autostart") and saved.get("model") and model_path(saved["model"]):
        try:
            _start_server(_validate_serve(saved))
            print(f"系統訊息：自動啟動 vLLM（{saved['model']}）", flush=True)
        except HTTPException as e:
            print(f"⚠️ 自動啟動失敗：{e.detail}", flush=True)


def shutdown():
    _stop_server(wait=20)


# ==========================================
# One port: the console under /admin, everything else goes to vLLM
# ==========================================
@app.get("/admin")
def admin_redirect():
    return RedirectResponse("/admin/")


app.mount("/admin", StaticFiles(directory=os.path.join(APP_DIR, "web"), html=True), name="web")

PROXY = httpx.AsyncClient(base_url=f"http://127.0.0.1:{VLLM_PORT}", timeout=httpx.Timeout(None, connect=5))
HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
               "transfer-encoding", "upgrade", "host", "content-length"}


def _api_error(status, msg):
    return JSONResponse(status_code=status, content={"error": {"message": msg, "type": "service_unavailable",
                                                               "code": status}})


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def vllm_proxy(path: str, request: Request):
    if path == "":
        return RedirectResponse("/admin/")
    if not alive(SERVE["proc"]):
        return _api_error(503, "No model is being served. Load one at /admin.")
    headers = [(k, v) for k, v in request.headers.items() if k.lower() not in HOP_HEADERS]
    req = PROXY.build_request(request.method, "/" + path, params=request.query_params, headers=headers,
                              content=await request.body())
    try:
        r = await PROXY.send(req, stream=True)
    except httpx.TransportError as e:
        print("proxy error:", repr(e), flush=True)
        return _api_error(503, "vLLM is still starting. Try again shortly.")
    out = {k: v for k, v in r.headers.items() if k.lower() not in HOP_HEADERS}
    return StreamingResponse(r.aiter_raw(), status_code=r.status_code, headers=out, background=BackgroundTask(r.aclose))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("host", "0.0.0.0"), port=int(os.environ.get("port", "7890")),
                log_level="warning")
