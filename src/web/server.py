"""Local HTTP Web Server for the Grounded HOSE Banking AI Investment Advisor."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse
import webbrowser

from src.llm.model_selector import (
    build_model_inventory,
    normalize_ollama_url,
    prompt_select_model,
    validate_model_name,
)
from src.utils.logger import setup_logger
from src.utils.paths import OUTPUTS_DIR
from src.utils.config import load_research_config
from src.web.research import validation_end
from scripts.audit_phase04 import available_runs, replay
from src.web.advisor_engine import InvestmentAdvisorService

logger = setup_logger("web_server")

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AdvisorHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a shared `InvestmentAdvisorService`."""

    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        service: InvestmentAdvisorService,
        *,
        local_model: Optional[str] = None,
        ollama_url: Optional[str] = None,
    ):
        self.service = service
        llm = load_research_config()["llm"]
        self.local_model = validate_model_name(local_model) if local_model else llm["roles"]["agent"]
        self.ollama_url = normalize_ollama_url(ollama_url)
        os.environ["OLLAMA_BASE_URL"] = self.ollama_url
        super().__init__(server_address, handler_cls)


class AdvisorRequestHandler(BaseHTTPRequestHandler):
    """REST + Static asset handler for the AI Investment Advisor web UI."""

    server_version = "HOSEAdvisorWeb/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("HTTP %s - %s", self.address_string(), format % args)

    def _is_allowed_origin(self, origin: str) -> bool:
        o = str(origin or "").strip().lower()
        if not o:
            return False
        if o.startswith(("chrome-extension://", "moz-extension://")):
            return True
        parsed = urlparse(o)
        return parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1"}

    def _apply_cors_headers(self) -> None:
        origin = self.headers.get("Origin", "")
        if self._is_allowed_origin(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._apply_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_bytes(self, status: int, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self._apply_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _serve_file(self, file_path: Path, allowed_root: Optional[Path] = None) -> None:
        try:
            resolved = file_path.resolve()
            root_dir = (allowed_root or STATIC_DIR).resolve()
            if not resolved.is_relative_to(root_dir) or not resolved.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
        except OSError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        mime, _ = mimetypes.guess_type(str(resolved))
        ctype = mime or "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/javascript":
            ctype = f"{ctype}; charset=utf-8"
        self._send_bytes(HTTPStatus.OK, ctype, resolved.read_bytes())

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            return None
        if length < 0 or length > 1_048_576:
            return None
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        svc: InvestmentAdvisorService = self.server.service  # type: ignore[attr-defined]

        if path == "/" or path == "/index.html":
            self._serve_file(STATIC_DIR / "index.html")
            return

        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            return

        if path == "/reports/replay":
            self._serve_file(
                OUTPUTS_DIR / "paper_trading" / "ai_trading_live_replay.html",
                allowed_root=OUTPUTS_DIR / "paper_trading",
            )
            return

        if path == "/reports/live-dashboard":
            self._serve_file(
                OUTPUTS_DIR / "live_bot" / "live_dashboard.html",
                allowed_root=OUTPUTS_DIR / "live_bot",
            )
            return

        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            if not rel or ".." in rel or "\\" in rel:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            self._serve_file(STATIC_DIR / rel)
            return

        if path == "/api/validation":
            try:
                runs = available_runs()
                default = runs[0] if runs else "phase04"
                run = qs.get("run", [default])[0]
                self._send_json(HTTPStatus.OK, replay(as_of=validation_end(), include_records=True, run=run))
            except FileNotFoundError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Chưa có nhật ký Phase 04 hoặc dữ liệu kiểm định."})
            except (ValueError, KeyError, TypeError) as exc:
                logger.warning("Validation replay failed: %s", exc)
                self._send_json(HTTPStatus.CONFLICT, {"error": "Không thể kiểm chứng nhật ký với dữ liệu hiện có."})
            return

        if path == "/api/llm/models":
            probe_url = qs.get("ollama_url", [""])[0].strip() or self.server.ollama_url
            try:
                inv = build_model_inventory(host=probe_url, active_model=self.server.local_model)
                inv["configured_ollama_url"] = self.server.ollama_url
                self._send_json(HTTPStatus.OK, inv)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                logger.error(f"/api/llm/models error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Không thể kiểm tra danh sách model: {exc}"})
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {
                "status": "ok",
                "as_of": svc.as_of,
                "synced_at": svc.manifest.get("synced_at", ""),
                "data_source_mode": svc.data_source_mode,
                "syncing": svc.is_syncing,
                "auto_sync": svc.get_auto_sync_status(),
                "active_model": self.server.local_model,
                "ollama_url": self.server.ollama_url,
            })
            return

        if path == "/api/state":
            try:
                cap = qs.get("capital", ["500000000"])[0]
                risk = qs.get("risk", ["balanced"])[0]
                p0_flag = str(qs.get("p0", ["1"])[0]).lower() not in {"0", "false", "no"}
                self._send_json(HTTPStatus.OK, svc.get_dashboard_state(capital_vnd=cap, risk_profile=risk, p0_guard=p0_flag))
            except Exception as exc:
                logger.error(f"/api/state error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi tải trạng thái danh mục: {exc}"})
            return

        if path.startswith("/api/ticker/"):
            ticker = path[len("/api/ticker/"):].strip("/")
            days_str = qs.get("days", ["90"])[0]
            try:
                days = int(days_str)
            except ValueError:
                days = 90
            try:
                detail = svc.get_ticker_detail(ticker=ticker, days=days)
                if detail is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown ticker: {ticker}"})
                    return
                self._send_json(HTTPStatus.OK, detail)
            except Exception as exc:
                logger.error(f"/api/ticker error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi tải dữ liệu mã {ticker}: {exc}"})
            return

        if path == "/api/news":
            ticker = qs.get("ticker", ["ALL"])[0]
            query = qs.get("q", [""])[0]
            mat = qs.get("materiality", ["ALL"])[0]
            src = qs.get("source", ["ALL"])[0]
            lim_str = qs.get("limit", ["30"])[0]
            try:
                limit = int(lim_str)
            except ValueError:
                limit = 30
            try:
                self._send_json(
                    HTTPStatus.OK,
                    svc.get_news_feed(ticker=ticker, query=query, materiality=mat, source=src, limit=limit),
                )
            except Exception as exc:
                logger.error(f"/api/news error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi tải tin tức: {exc}"})
            return

        if path == "/api/events":
            ticker = qs.get("ticker", ["ALL"])[0]
            ev_type = qs.get("type", ["ALL"])[0]
            lim_str = qs.get("limit", ["40"])[0]
            try:
                limit = int(lim_str)
            except ValueError:
                limit = 40
            try:
                self._send_json(
                    HTTPStatus.OK,
                    svc.get_corporate_events(ticker=ticker, event_type=ev_type, limit=limit),
                )
            except Exception as exc:
                logger.error(f"/api/events error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi tải sự kiện doanh nghiệp: {exc}"})
            return

        if path == "/api/digest":
            ticker = qs.get("ticker", ["ALL"])[0]
            mode = qs.get("mode", ["rule"])[0]
            days_str = qs.get("days", ["7"])[0]
            cap = qs.get("capital", ["500000000"])[0]
            risk = qs.get("risk", ["balanced"])[0]
            p0_flag = str(qs.get("p0", ["1"])[0]).lower() not in {"0", "false", "no"}
            provider = "ollama"
            model = self.server.local_model
            try:
                days = int(days_str)
            except ValueError:
                days = 7
            try:
                self._send_json(
                    HTTPStatus.OK,
                    svc.get_notification_digest(
                        window_days=days,
                        ticker=ticker,
                        mode=mode,
                        capital_vnd=cap,
                        risk_profile=risk,
                        p0_guard=p0_flag,
                        provider=provider,
                        model=model,
                    ),
                )
            except Exception as exc:
                logger.error(f"/api/digest error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi tạo bản tóm tắt gom nhóm: {exc}"})
            return

        if path == "/api/push/config":
            try:
                self._send_json(HTTPStatus.OK, svc.get_push_config())
            except Exception as exc:
                logger.error(f"/api/push/config GET error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi đọc cấu hình đẩy thông báo: {exc}"})
            return

        if path == "/api/push/preview":
            mode = qs.get("mode", ["rule"])[0]
            days_str = qs.get("days", ["3"])[0]
            cap = qs.get("capital", ["500000000"])[0]
            risk = qs.get("risk", ["balanced"])[0]
            p0_flag = str(qs.get("p0", ["1"])[0]).lower() not in {"0", "false", "no"}
            provider = "ollama"
            model = self.server.local_model
            try:
                days = int(days_str)
            except ValueError:
                days = 3
            try:
                self._send_json(
                    HTTPStatus.OK,
                    svc.get_push_preview(
                        window_days=days,
                        mode=mode,
                        capital_vnd=cap,
                        risk_profile=risk,
                        p0_guard=p0_flag,
                        provider=provider,
                        model=model,
                    ),
                )
            except Exception as exc:
                logger.error(f"/api/push/preview error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi xem trước tin nhắn ĐT: {exc}"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        svc: InvestmentAdvisorService = self.server.service  # type: ignore[attr-defined]
        origin = self.headers.get("Origin")
        if origin and not self._is_allowed_origin(origin):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Untrusted origin"})
            return
        body = self._read_json_body()
        if body is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON request body."})
            return

        if path == "/api/chat":
            msg = str(body.get("message", "")).strip()
            if not msg:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Trường 'message' không được để trống."})
                return
            history = body.get("history") if isinstance(body.get("history"), list) else None
            use_llm = bool(body.get("use_llm", False))
            provider = "ollama"
            model = self.server.local_model
            cap = body.get("capital", 500_000_000.0)
            risk = str(body.get("risk", "balanced"))
            p0_guard = bool(body.get("p0_guard", True))
            try:
                res = svc.chat(
                    message=msg,
                    history=history,
                    capital_vnd=cap,
                    risk_profile=risk,
                    p0_guard=p0_guard,
                    use_llm=use_llm,
                    provider=provider,
                    model=model,
                )
                self._send_json(HTTPStatus.OK, res)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                logger.error(f"/api/chat error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi xử lý chatbot: {exc}"})
            return

        if path == "/api/sync":
            mode = str(body.get("mode", "online_hedge"))
            raw_max = body.get("max_new_news", 15)
            try:
                max_news = 15 if raw_max is None or raw_max == "" else int(raw_max)
            except (TypeError, ValueError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Trường 'max_new_news' phải là số nguyên hợp lệ."})
                return
            if svc.use_release:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Bản nghiên cứu chỉ đọc dữ liệu đã kiểm chứng."})
                return
            cap = body.get("capital", 500_000_000.0)
            risk = str(body.get("risk", "balanced"))
            p0_guard = bool(body.get("p0_guard", True))
            provider = "ollama"
            model = self.server.local_model
            try:
                status, payload = svc.sync_from_internet(
                    mode=mode,
                    max_new_news=max_news,
                    capital_vnd=cap,
                    risk_profile=risk,
                    p0_guard=p0_guard,
                    provider=provider,
                    model=model,
                )
                self._send_json(status, payload)
            except Exception as exc:
                logger.error(f"/api/sync error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi đồng bộ dữ liệu: {exc}"})
            return

        if path == "/api/extension/analyze-page":
            title = str(body.get("title", "")).strip()
            snippet = str(body.get("snippet", "")).strip()
            url = str(body.get("url", "")).strip()
            mode = str(body.get("mode", "rule"))
            cap = body.get("capital", 500_000_000.0)
            risk = str(body.get("risk", "balanced"))
            p0_guard = bool(body.get("p0_guard", True))
            provider = "ollama"
            model = self.server.local_model
            try:
                res = svc.analyze_cafef_page(
                    title=title,
                    snippet=snippet,
                    url=url,
                    mode=mode,
                    capital_vnd=cap,
                    risk_profile=risk,
                    p0_guard=p0_guard,
                    provider=provider,
                    model=model,
                )
                self._send_json(HTTPStatus.OK, res)
            except Exception as exc:
                logger.error(f"/api/extension/analyze-page error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi phân tích trang CafeF: {exc}"})
            return

        if path in {"/api/push/config", "/api/push/send", "/api/llm/config"}:
            # Keep write operations same-origin. Extension reads remain available.
            if origin and origin != "http://" + self.headers.get("Host", ""):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Use the local dashboard for changes."})
                return

        if path == "/api/llm/config":
            try:
                raw_model = body.get("model")
                raw_url = body.get("ollama_url")
                if raw_model is not None and str(raw_model).strip():
                    self.server.local_model = validate_model_name(str(raw_model))
                if raw_url is not None and str(raw_url).strip():
                    self.server.ollama_url = normalize_ollama_url(str(raw_url))
                    os.environ["OLLAMA_BASE_URL"] = self.server.ollama_url
                inv = build_model_inventory(host=self.server.ollama_url, active_model=self.server.local_model)
                inv["ok"] = True
                inv["configured_ollama_url"] = self.server.ollama_url
                self._send_json(HTTPStatus.OK, inv)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                logger.error(f"/api/llm/config error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi cập nhật cấu hình LLM: {exc}"})
            return

        if path == "/api/push/config":
            try:
                updated = svc.update_push_config(body)
                self._send_json(HTTPStatus.OK, {"ok": True, "config": updated})
            except Exception as exc:
                logger.error(f"/api/push/config POST error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi lưu cấu hình đẩy thông báo: {exc}"})
            return

        if path == "/api/push/send":
            mode = str(body.get("mode", "rule"))
            force = bool(body.get("force", True))
            try:
                days = int(body.get("days", 7))
            except (TypeError, ValueError):
                days = 7
            cap = body.get("capital", 500_000_000.0)
            risk = str(body.get("risk", "balanced"))
            p0_guard = bool(body.get("p0_guard", True))
            provider = "ollama"
            model = self.server.local_model
            try:
                res = svc.push_digest_to_mobile(
                    window_days=days,
                    mode=mode,
                    force=force,
                    capital_vnd=cap,
                    risk_profile=risk,
                    p0_guard=p0_guard,
                    provider=provider,
                    model=model,
                )
                self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
            except Exception as exc:
                logger.error(f"/api/push/send error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi gửi thông báo về điện thoại: {exc}"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})


def create_web_server(
    host: str = "127.0.0.1",
    port: int = 8501,
    service: Optional[InvestmentAdvisorService] = None,
    *,
    local_model: Optional[str] = None,
    ollama_url: Optional[str] = None,
) -> AdvisorHTTPServer:
    """Create and bind an `AdvisorHTTPServer` ready to call `serve_forever()`."""
    svc = service or InvestmentAdvisorService()
    return AdvisorHTTPServer(
        (host, int(port)),
        AdvisorRequestHandler,
        svc,
        local_model=local_model,
        ollama_url=ollama_url,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Grounded HOSE AI Investment Advisor Web App.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--model", default=None, help="Initial Ollama model (e.g. qwen2.5:14b, qwen3:4b)")
    parser.add_argument("--ollama-url", default=None, help="Initial Ollama URL (local or Colab HTTPS tunnel)")
    parser.add_argument("--pick-model", action="store_true", help="Open interactive model selector at startup")
    parser.add_argument("--auto-sync-minutes", type=int, default=30, help="Autonomous background sync interval (minutes)")
    parser.add_argument("--no-auto-sync", action="store_true", help="Disable autonomous background sync thread")
    args = parser.parse_args()

    chosen_model = args.model
    chosen_url = args.ollama_url
    if args.pick_model:
        default_m = load_research_config()["llm"]["roles"]["agent"]
        picked = prompt_select_model(default_model=default_m, host=chosen_url)
        chosen_model = picked["model"]
        chosen_url = picked["ollama_url"]

    httpd = create_web_server(
        host=args.host,
        port=args.port,
        local_model=chosen_model,
        ollama_url=chosen_url,
    )
    if not httpd.service.use_release and not args.no_auto_sync and args.auto_sync_minutes > 0:
        httpd.service.start_auto_sync(interval_minutes=args.auto_sync_minutes)
    url = f"http://{args.host}:{httpd.server_address[1]}"
    logger.info(f"HOSE AI Investment Advisor Web đang chạy tại: {url}")
    print(f"HOSE AI Investment Advisor Web listening on {url}", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Đang dừng Web Server...")
    finally:
        httpd.service.stop_auto_sync()
        httpd.server_close()


if __name__ == "__main__":
    main()
