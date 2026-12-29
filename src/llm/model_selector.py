"""Shared Ollama model catalog, VRAM-aware recommendation, and interactive picker.

Supports switching seamlessly between Google Colab Pro GPUs (A100/L4/T4) and
local fallback hardware (e.g. 4 GB VRAM laptops) without editing research.yaml,
while keeping per-model output directories and provenance metadata strictly isolated.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

import requests

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,120}$")
RUN_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class ModelPreset:
    name: str
    size_gb: float
    min_vram_gb: float
    tier: str
    hardware_hint: str
    note: str


MODEL_CATALOG: tuple[ModelPreset, ...] = (
    ModelPreset(
        name="qwen2.5:32b",
        size_gb=19.8,
        min_vram_gb=24.0,
        tier="colab_a100",
        hardware_hint="Colab Pro A100 (40 GB)",
        note="Chất lượng suy luận tài chính & JSON cao nhất cho bản chạy chính thức.",
    ),
    ModelPreset(
        name="qwen2.5:14b",
        size_gb=9.0,
        min_vram_gb=12.0,
        tier="colab_l4_t4",
        hardware_hint="Colab Pro L4 (24 GB) / T4 (15 GB)",
        note="Khuyên dùng trên Colab Pro: tiếng Việt tốt, JSON ổn định, tiết kiệm Compute Units.",
    ),
    ModelPreset(
        name="qwen3:8b",
        size_gb=5.2,
        min_vram_gb=8.0,
        tier="colab_t4",
        hardware_hint="Colab T4 (15 GB) / GPU >= 8 GB",
        note="Tốc độ cao trên T4, suy luận tốt hơn thế hệ 2.5 cỡ nhỏ.",
    ),
    ModelPreset(
        name="qwen2.5:7b",
        size_gb=4.7,
        min_vram_gb=6.0,
        tier="mid_gpu",
        hardware_hint="GPU 6–8 GB (hoặc 4 GB chạy lai RAM)",
        note="Mạnh hơn hẳn 3B về phân tích tài chính & schema.",
    ),
    ModelPreset(
        name="qwen3:4b",
        size_gb=2.5,
        min_vram_gb=4.0,
        tier="local_4gb",
        hardware_hint="Laptop GPU 4 GB VRAM (RTX 3050)",
        note="Khuyên dùng khi chạy cục bộ trên máy 4 GB VRAM / 8 GB RAM.",
    ),
    ModelPreset(
        name="gemma3:4b",
        size_gb=3.3,
        min_vram_gb=4.0,
        tier="local_4gb",
        hardware_hint="Laptop GPU 4 GB VRAM (RTX 3050)",
        note="Tiếng Việt tự nhiên, bám sát văn bản nguồn tốt trên GPU 4 GB.",
    ),
    ModelPreset(
        name="qwen2.5:3b",
        size_gb=1.9,
        min_vram_gb=3.0,
        tier="baseline",
        hardware_hint="Baseline gốc DEC-004 (4 GB VRAM / CPU)",
        note="Model baseline mặc định đã phê duyệt trong DEC-004.",
    ),
)

CATALOG_BY_NAME: dict[str, ModelPreset] = {m.name: m for m in MODEL_CATALOG}


def validate_model_name(name: str) -> str:
    cleaned = str(name or "").strip()
    if not cleaned or not MODEL_NAME_RE.fullmatch(cleaned):
        raise ValueError(f"Tên model Ollama không hợp lệ: {name!r}")
    return cleaned


def normalize_ollama_url(url: str | None) -> str:
    raw = str(url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL Ollama phải bắt đầu bằng http:// hoặc https:// và có tên miền hợp lệ.")
    if parsed.username or parsed.password:
        raise ValueError("Không truyền thông tin đăng nhập trực tiếp trong URL Ollama.")
    return raw


def model_slug(model_name: str) -> str:
    cleaned = validate_model_name(model_name).lower()
    slug = re.sub(r"[^a-z0-9._-]+", "_", cleaned).strip("._-")
    if not slug or not RUN_SLUG_RE.fullmatch(slug):
        raise ValueError(f"Không thể tạo mã thư mục an toàn cho model: {model_name!r}")
    return slug


def phase04_run_name_for_model(model_name: str, default_model: str) -> str:
    """Keep default DEC-004 model at 'phase04'; isolate alternate models in 'phase04_model_<slug>'."""
    clean = validate_model_name(model_name)
    if clean == str(default_model).strip():
        return "phase04"
    return f"phase04_model_{model_slug(clean)}"


def detect_gpu_info() -> dict[str, Any]:
    """Detect NVIDIA GPU name and total VRAM in GB when nvidia-smi is available."""
    if not shutil.which("nvidia-smi"):
        return {"available": False, "name": None, "vram_gb": None}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0] if out else ""
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 2:
            return {
                "available": True,
                "name": parts[0],
                "vram_gb": round(float(parts[1]) / 1024.0, 2),
            }
    except Exception:
        pass
    return {"available": False, "name": None, "vram_gb": None}


def inspect_ollama_server(host: str | None = None, *, timeout_s: float = 4.0) -> dict[str, Any]:
    """Query Ollama /api/tags and /api/version without failing hard when offline."""
    url = normalize_ollama_url(host)
    result: dict[str, Any] = {
        "host": url,
        "reachable": False,
        "version": None,
        "installed": [],
        "digests": {},
        "error": None,
    }
    try:
        with requests.Session() as session:
            session.trust_env = False
            tags_resp = session.get(f"{url}/api/tags", timeout=timeout_s)
            tags_resp.raise_for_status()
            models = tags_resp.json().get("models", [])
            installed: list[str] = []
            digests: dict[str, str] = {}
            for item in models:
                name = str(item.get("name", "")).strip()
                if not name:
                    continue
                installed.append(name)
                if item.get("digest"):
                    digests[name] = str(item["digest"])
            ver = None
            try:
                ver_resp = session.get(f"{url}/api/version", timeout=timeout_s)
                if ver_resp.ok:
                    ver = ver_resp.json().get("version")
            except Exception:
                ver = None
            result.update({
                "reachable": True,
                "version": ver,
                "installed": installed,
                "digests": digests,
            })
    except Exception as exc:
        result["error"] = str(exc)
    return result


def recommend_model(vram_gb: float | None, installed: Sequence[str] = ()) -> str:
    """Recommend the highest-quality catalog preset that fits detected GPU VRAM."""
    if vram_gb is not None:
        for preset in MODEL_CATALOG:
            if vram_gb >= preset.min_vram_gb:
                return preset.name
    for preset in MODEL_CATALOG:
        if preset.name in installed:
            return preset.name
    return "qwen2.5:3b"


def build_model_inventory(
    *,
    host: str | None = None,
    active_model: str = "qwen2.5:3b",
    include_gpu: bool = True,
) -> dict[str, Any]:
    """Combine static catalog presets with live Ollama server tags and hardware hints."""
    server = inspect_ollama_server(host)
    gpu = detect_gpu_info() if include_gpu else {"available": False, "name": None, "vram_gb": None}
    installed_set = set(server["installed"])
    vram_gb = gpu.get("vram_gb")
    recommended = recommend_model(vram_gb, server["installed"])

    options: list[dict[str, Any]] = []
    seen: set[str] = set()
    for preset in MODEL_CATALOG:
        row = asdict(preset)
        row["installed"] = preset.name in installed_set
        row["digest"] = server["digests"].get(preset.name)
        row["fits_gpu"] = True if vram_gb is None else bool(vram_gb >= preset.min_vram_gb)
        row["recommended"] = preset.name == recommended
        row["active"] = preset.name == active_model
        options.append(row)
        seen.add(preset.name)

    # Include any extra custom Ollama models already installed on the host/Colab
    for name in server["installed"]:
        if name in seen:
            continue
        options.append({
            "name": name,
            "size_gb": None,
            "min_vram_gb": None,
            "tier": "custom",
            "hardware_hint": "Model đã cài trên máy chủ Ollama",
            "note": "Model tùy chỉnh đang có sẵn trên Ollama.",
            "installed": True,
            "digest": server["digests"].get(name),
            "fits_gpu": True,
            "recommended": False,
            "active": name == active_model,
        })

    return {
        "active_model": active_model,
        "recommended_model": recommended,
        "ollama_url": server["host"],
        "ollama_reachable": server["reachable"],
        "ollama_version": server["version"],
        "ollama_error": server["error"],
        "gpu": gpu,
        "models": options,
    }


def apply_model_override(
    cfg: dict[str, Any],
    model_name: str,
    *,
    digest: str | None = None,
    runtime_version: str | None = None,
) -> dict[str, Any]:
    """Return a copy of research config targeting the chosen Ollama model for all roles."""
    clean = validate_model_name(model_name)
    updated = deepcopy(cfg)
    llm = updated["llm"]
    default_agent = str(llm["roles"]["agent"])
    llm["roles"]["agent"] = clean
    llm["roles"]["judge"] = clean
    llm["roles"]["extractor"] = clean
    if digest:
        llm["model_digest"] = str(digest)
    elif clean != default_agent:
        llm["model_digest"] = f"unverified:{clean}"
    if runtime_version:
        llm["runtime_version"] = str(runtime_version)
    return updated


def ensure_local_model_pulled(model_name: str, *, host: str | None = None) -> dict[str, Any]:
    """Pull an Ollama model if missing locally (only when targeting localhost)."""
    clean = validate_model_name(model_name)
    server = inspect_ollama_server(host)
    if clean in server["installed"]:
        return server
    parsed = urlparse(server["host"])
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise RuntimeError(
            f"Model '{clean}' chưa có trên máy chủ Ollama từ xa ({server['host']}). "
            f"Hãy chạy `ollama pull {clean}` trên Colab/máy chủ trước."
        )
    if not shutil.which("ollama"):
        raise RuntimeError("Không tìm thấy lệnh `ollama` trên máy để tự động tải model.")
    subprocess.run(["ollama", "pull", clean], check=True)
    return inspect_ollama_server(server["host"])


def prompt_select_model(
    *,
    default_model: str = "qwen2.5:3b",
    host: str | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    allow_pull: bool = True,
) -> dict[str, Any]:
    """Interactive terminal menu to pick an Ollama model with VRAM hints and status."""
    inv = build_model_inventory(host=host, active_model=default_model)
    models = inv["models"]
    gpu = inv["gpu"]
    gpu_line = (
        f"{gpu['name']} ({gpu['vram_gb']} GB VRAM)"
        if gpu["available"]
        else "Không phát hiện GPU NVIDIA cục bộ (hoặc đang dùng Ollama từ xa)"
    )
    output_fn("\n=== CHỌN MODEL OLLAMA ===")
    output_fn(f"Ollama host : {inv['ollama_url']} ({'Sẵn sàng' if inv['ollama_reachable'] else 'Chưa kết nối'})")
    output_fn(f"Phần cứng   : {gpu_line}")
    output_fn(f"Gợi ý nhanh : {inv['recommended_model']}")
    output_fn("")

    default_idx = 1
    for idx, item in enumerate(models, start=1):
        if item["name"] == default_model:
            default_idx = idx
        tags = []
        if item["installed"]:
            tags.append("Đã tải")
        else:
            tags.append("Chưa tải")
        if item["recommended"]:
            tags.append("Gợi ý")
        if not item["fits_gpu"]:
            tags.append("Nặng hơn VRAM")
        size_txt = f"~{item['size_gb']}GB" if item["size_gb"] else "custom"
        output_fn(
            f"  [{idx}] {item['name']:<14} ({size_txt:<6}) | {' · '.join(tags):<28} | {item['hardware_hint']}"
        )

    output_fn(f"\nNhập số [1-{len(models)}], gõ tên model Ollama bất kỳ, hoặc nhấn Enter để giữ [{default_idx}: {default_model}]:")
    choice = input_fn("> ").strip()
    if not choice:
        selected = models[default_idx - 1]["name"]
    elif choice.isdigit() and 1 <= int(choice) <= len(models):
        selected = models[int(choice) - 1]["name"]
    else:
        selected = validate_model_name(choice)

    selected_meta = next((m for m in models if m["name"] == selected), None)
    if selected_meta and not selected_meta["fits_gpu"]:
        output_fn(
            f"[Cảnh báo] Model '{selected}' cần >= {selected_meta['min_vram_gb']} GB VRAM, "
            f"có thể chạy chậm hoặc tràn bộ nhớ trên GPU hiện tại."
        )

    server = inspect_ollama_server(inv["ollama_url"])
    if allow_pull and server["reachable"] and selected not in server["installed"]:
        parsed = urlparse(inv["ollama_url"])
        if parsed.hostname in {"127.0.0.1", "localhost"}:
            ans = input_fn(f"Model '{selected}' chưa tải trên máy. Tải ngay bằng `ollama pull {selected}`? [Y/n]: ").strip().lower()
            if ans in {"", "y", "yes"}:
                server = ensure_local_model_pulled(selected, host=inv["ollama_url"])

    return {
        "model": selected,
        "ollama_url": inv["ollama_url"],
        "digest": server["digests"].get(selected),
        "runtime_version": server["version"],
        "installed": selected in server["installed"],
        "gpu": gpu,
    }


def is_interactive_terminal() -> bool:
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False
