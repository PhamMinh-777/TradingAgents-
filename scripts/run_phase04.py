"""Phase 04 CLI: Run Controlled Multi-Agent Prototype on train/validation (never touches locked test)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.agents.orchestrator import MultiAgentPipeline
from src.agents.runtime import LocalAgentLLM
from src.data.phase02 import ZONE, eligible
from src.eventstudy.market import priors as event_study_priors, study as event_study_run
from src.features.pipeline import fit_scaler, targets, technical
from src.llm.model_selector import (
    apply_model_override,
    inspect_ollama_server,
    is_interactive_terminal,
    normalize_ollama_url,
    phase04_run_name_for_model,
    prompt_select_model,
    validate_model_name,
)
from src.regime.causal import Detector
from src.reporting.validation import summarize_validation
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR


def _load_extracted_signals(root: Path, *, as_of) -> pd.DataFrame | None:
    folder = root / "outputs" / "tables" / "phase03"
    if not folder.exists():
        return None
    frames = []
    for p in sorted(folder.glob("*.parquet")):
        if p.name.startswith("candidate_titles"):
            continue
        df = pd.read_parquet(p)
        if "candidate_only" in df and df["candidate_only"].any():
            continue
        if {"source_id", "evidence_time", "status"}.issubset(df.columns):
            frames.append(eligible(df, "evidence_time", as_of=as_of))
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(subset=["source_id", "evidence_time"], keep="last")


def _build_reference_risk_rows(
    bars_all: pd.DataFrame,
    decision_dates: list[pd.Timestamp],
    tickers: list[str],
) -> pd.DataFrame:
    """
    Construct neutral, unlevered historical reference risk snapshots (0 shares, 0 exposure/drawdown)
    using actual point-in-time close and previous-session close as reference price.
    Compatible with Phase 05 `src.agents.phase05.RiskSnapshot`.
    """
    rows = []
    for ticker in tickers:
        sub = bars_all[bars_all["ticker"] == ticker].sort_values("trade_date").reset_index(drop=True)
        sub["prev_close"] = sub["close"].shift(1).fillna(sub["close"])
        sub_by_date = {pd.Timestamp(r.trade_date).date(): r for r in sub.itertuples()}
        for dt in decision_dates:
            r = sub_by_date.get(dt.date())
            if r is None:
                continue
            rows.append({
                "ticker": ticker,
                "decision_at": dt,
                "available_at": dt,
                "shares": 0,
                "reference": float(r.prev_close),
                "close": float(r.close),
                "drawdown": 0.0,
                "concentration": 0.0,
                "exposure": 0.0,
            })
    return pd.DataFrame(rows)


def run_phase04(
    *,
    root: Path = ROOT_DIR,
    start_date: str | None = None,
    end_date: str | None = None,
    step_sessions: int | None = None,
    limit_dates: int | None = None,
    tickers: list[str] | None = None,
    export_phase05: bool = True,
    quiet: bool = False,
    model: str | None = None,
    ollama_url: str | None = None,
    output_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    cfg = load_research_config()
    default_model = str(cfg["llm"]["roles"]["agent"])
    active_host = normalize_ollama_url(ollama_url)
    selected_model = validate_model_name(model) if model else default_model
    is_default_model = selected_model == default_model
    server_info = inspect_ollama_server(active_host)
    if not is_default_model:
        cfg = apply_model_override(
            cfg,
            selected_model,
            digest=server_info["digests"].get(selected_model),
            runtime_version=server_info["version"] or cfg["llm"]["runtime_version"],
        )
    run_folder_name = phase04_run_name_for_model(selected_model, default_model)
    base = root / cfg["data"]["processed_dir"]
    all_tickers = cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]
    selected_tickers = tickers or all_tickers
    if len(set(selected_tickers)) != len(selected_tickers) or not set(selected_tickers) <= set(all_tickers):
        raise ValueError("Expected unique approved tickers")
    if step_sessions is None:
        step_sessions = cfg["trading"]["decision_every_n_days"]
    if step_sessions < 1:
        raise ValueError("Expected positive step_sessions")

    val_start = pd.Timestamp(cfg["dates"]["splits"]["validation"]["start"], tz=ZONE)
    test_start = pd.Timestamp(cfg["dates"]["splits"]["test"]["start"], tz=ZONE)
    validation = cfg["dates"]["splits"]["validation"]
    req_start = pd.Timestamp(start_date or validation["start"], tz=ZONE)
    req_end = pd.Timestamp(end_date or validation["end"], tz=ZONE) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    if req_end >= test_start:
        raise ValueError("Phase 04 cannot run on locked test split")
    if not val_start <= req_start <= req_end:
        raise ValueError("Use chronological validation dates")

    # Load isolated train + validation partitions (never touches test)
    bars_train = pd.read_parquet(base / "train" / "ohlcv_long.parquet")
    bars_val = pd.read_parquet(base / "validation" / "ohlcv_long.parquet")
    bars_all = pd.concat([bars_train, bars_val], ignore_index=True)

    vni_train = pd.read_parquet(base / "train" / "vnindex.parquet")
    vni_val = pd.read_parquet(base / "validation" / "vnindex.parquet")
    vni_all = pd.concat([vni_train, vni_val], ignore_index=True)

    sess_train = pd.read_parquet(base / "train" / "sessions.parquet")
    sess_val = pd.read_parquet(base / "validation" / "sessions.parquet")
    sess_all = pd.concat([sess_train, sess_val], ignore_index=True)

    fund_all = pd.concat([
        pd.read_parquet(base / "train" / "fundamentals.parquet"),
        pd.read_parquet(base / "validation" / "fundamentals.parquet"),
    ], ignore_index=True)

    disc_train = pd.read_parquet(base / "train" / "disclosures.parquet")
    disc_all = pd.concat([
        disc_train,
        pd.read_parquet(base / "validation" / "disclosures.parquet"),
    ], ignore_index=True)

    news_all = pd.concat([
        pd.read_parquet(base / "train" / "news.parquet"),
        pd.read_parquet(base / "validation" / "news.parquet"),
    ], ignore_index=True)

    extracted_signals = _load_extracted_signals(root, as_of=req_end)

    # Fit strictly causal train-only Regime Detector & Event Study table (cutoff <= 2024-12-31)
    train_cutoff = cfg["dates"]["splits"]["train"]["end"] + "T23:59:59+07:00"
    regime_detector = Detector.fit(vni_train, as_of=train_cutoff)
    es_table, _ = event_study_run(vni_train, bars_train, disc_train, as_of=train_cutoff)

    # Fit / load train-only scaler (strictly <= 2024-12-31)
    scaler_path = root / "outputs" / "artifacts" / "phase03_train_scaler.json"
    if scaler_path.exists():
        scaler_stats = json.loads(scaler_path.read_text(encoding="utf-8"))
    else:
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        train_cutoff = cfg["dates"]["splits"]["train"]["end"] + "T23:59:59+07:00"
        tech_train = technical(bars_train, sess_train, as_of=train_cutoff)
        scaler_stats = fit_scaler(tech_train, scaler_path, as_of=train_cutoff)

    # Build decision schedule from official validation sessions (15:00+07:00 session_close)
    val_sess = sess_val.sort_values("trade_date").copy()
    val_sess["decision_at"] = pd.to_datetime(val_sess["session_close"])
    val_sess = val_sess[
        (val_sess["decision_at"] >= req_start) & (val_sess["decision_at"] <= req_end)
    ]
    scheduled = val_sess.iloc[::max(1, step_sessions)]
    if limit_dates is not None and limit_dates > 0:
        scheduled = scheduled.head(limit_dates)
    decision_dates = list(scheduled["decision_at"])
    if not decision_dates:
        raise ValueError("No validation decision sessions matched the requested date range")

    llm_runtime = LocalAgentLLM(
        cfg=cfg,
        cache_dir=cache_dir,
        host=active_host,
        strict_runtime_version=is_default_model,
    )
    pipeline = MultiAgentPipeline(llm=llm_runtime, cfg=cfg, prompts_root=root)
    decisions: list[dict[str, Any]] = []
    all_votes: list[dict[str, Any]] = []

    total_steps = len(decision_dates) * len(selected_tickers)
    done = 0
    for dt in decision_dates:
        reg_obs = regime_detector.observe(vni_all, as_of=dt)
        reg_summary = {
            "state": reg_obs["state"],
            "volatile": bool(reg_obs["volatile"]),
            "observed_at": reg_obs["observed_at"],
        }
        ev_priors_all = event_study_priors(es_table, as_of=dt)
        ev_priors_compact = {
            et: {"mean_car_5d_pct": round(float(info["mean_car"]) * 100.0, 2), "n_train_events": int(info["n"])}
            for et, info in ev_priors_all.items()
        }
        for ticker in selected_tickers:
            rec, votes = pipeline.decide(
                ticker=ticker,
                as_of=dt,
                bars=bars_all,
                sessions=sess_all,
                fundamentals=fund_all,
                disclosures=disc_all,
                news=news_all,
                extracted_signals=extracted_signals,
                scaler_stats=scaler_stats,
                vnindex=vni_all,
                regime_context=reg_summary,
                event_priors=ev_priors_compact,
            )
            rec["model_name"] = selected_model
            decisions.append(rec)
            all_votes.extend(votes)
            done += 1
            if not quiet or done % 7 == 0 or done == total_steps:
                print(
                    f"[phase04] {done}/{total_steps} | {dt.date()} {ticker} -> "
                    f"{rec['trend_class']} (conf={rec['confidence']:.2f}, "
                    f"coord={rec['coordinator_audit_status']}, hits={rec['cache_hits']}/4, "
                    f"lat={rec['total_latency_s']:.1f}s)",
                    flush=True,
                )

    # Compute offline validation ground-truth labels strictly within validation for diagnostic audit
    val_end_cutoff = cfg["dates"]["splits"]["validation"]["end"] + "T23:59:59+07:00"
    val_targets = targets(bars_val, sess_val, as_of=val_end_cutoff)
    decisions, diagnostics = summarize_validation(decisions, val_targets, as_of=val_end_cutoff)

    out_dir = Path(output_dir) if output_dir is not None else (root / "outputs" / "tables" / run_folder_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "decisions.jsonl").open("w", encoding="utf-8") as f:
        for rec in decisions:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")

    dec_df = pd.DataFrame([
        {
            "ticker": r["ticker"],
            "as_of": r["as_of"],
            "trend_class": r["trend_class"],
            "realized_label": r["realized_label"],
            "realized_at": r["realized_at"],
            "confidence": r["confidence"],
            "coordinator_audit_status": r["coordinator_audit_status"],
            "coordinator_fallback_used": r["coordinator_fallback_used"],
            "tech_label": r["specialist_labels"]["technical_analyst"],
            "fund_label": r["specialist_labels"]["fundamental_analyst"],
            "news_label": r["specialist_labels"]["news_disclosure_analyst"],
            "tech_status": r["specialist_audit_statuses"]["technical_analyst"],
            "fund_status": r["specialist_audit_statuses"]["fundamental_analyst"],
            "news_status": r["specialist_audit_statuses"]["news_disclosure_analyst"],
            "total_input_tokens": r["total_input_tokens"],
            "total_output_tokens": r["total_output_tokens"],
            "total_latency_s": r["total_latency_s"],
            "cache_hits": r["cache_hits"],
        }
        for r in decisions
    ])
    dec_df.to_parquet(out_dir / "decisions.parquet", index=False)
    dec_df.to_csv(out_dir / "decisions.csv", index=False, encoding="utf-8-sig")

    # Audit & diagnostic summary
    summary = {
        **diagnostics,
        "run_name": out_dir.name,
        "model_name": selected_model,
        "model_digest": cfg["llm"]["model_digest"],
        "runtime_version": cfg["llm"]["runtime_version"],
        "ollama_url": active_host,
        "start_decision_at": decision_dates[0].isoformat(),
        "end_decision_at": decision_dates[-1].isoformat(),
        "decision_sessions": len(decision_dates),
        "tickers": selected_tickers,
        "total_input_tokens": int(dec_df["total_input_tokens"].sum()),
        "total_output_tokens": int(dec_df["total_output_tokens"].sum()),
        "total_latency_s": round(float(dec_df["total_latency_s"].sum()), 2),
        "api_cost_vnd": 0,
        "predicted_class_distribution": dec_df["trend_class"].value_counts().to_dict(),
    }
    if export_phase05 and set(selected_tickers) == set(all_tickers):
        val_dir = base / "validation"
        votes_df = pd.DataFrame(all_votes)
        votes_df.to_parquet(val_dir / "votes.parquet", index=False)
        cal_df = pd.DataFrame({"decision_at": decision_dates})
        cal_df.to_parquet(val_dir / "calendar.parquet", index=False)
        risk_df = _build_reference_risk_rows(bars_all, decision_dates, all_tickers)
        risk_df.to_parquet(val_dir / "risk.parquet", index=False)
        summary["exported_phase05_files"] = [
            "validation/votes.parquet",
            "validation/calendar.parquet",
            "validation/risk.parquet",
        ]

    (out_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    pd.DataFrame([
        {"metric": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}
        for k, v in summary.items()
    ]).to_csv(out_dir / "audit_summary.csv", index=False, encoding="utf-8-sig")

    print("PHASE04_SUMMARY:", json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", help="Validation start date (YYYY-MM-DD)")
    parser.add_argument("--end", help="Validation end date (YYYY-MM-DD)")
    parser.add_argument("--step-sessions", type=int, help="Decision cadence in trading sessions")
    parser.add_argument("--limit-dates", type=int, default=None, help="Limit number of decision dates (0/None = all)")
    parser.add_argument("--tickers", nargs="*", default=None, help="Optional subset of approved HOSE tickers")
    parser.add_argument("--model", default=None, help="Ollama model name (e.g. qwen2.5:14b, qwen3:4b, qwen2.5:3b)")
    parser.add_argument("--pick-model", action="store_true", help="Open interactive model selector before running")
    parser.add_argument("--ollama-url", default=None, help="Ollama server URL (local or Colab tunnel URL)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional output directory override")
    parser.add_argument("--no-export-phase05", action="store_true", help="Do not export votes/calendar/risk parquets")
    parser.add_argument("--quiet", action="store_true", help="Reduce per-decision logging")
    args = parser.parse_args()
    chosen_model = args.model
    chosen_url = args.ollama_url
    if args.pick_model or (chosen_model is None and is_interactive_terminal()):
        default_m = load_research_config()["llm"]["roles"]["agent"]
        picked = prompt_select_model(default_model=default_m, host=chosen_url)
        chosen_model = picked["model"]
        chosen_url = picked["ollama_url"]
    run_phase04(
        start_date=args.start,
        end_date=args.end,
        step_sessions=args.step_sessions,
        limit_dates=args.limit_dates,
        tickers=args.tickers if args.tickers else None,
        export_phase05=not args.no_export_phase05,
        quiet=args.quiet,
        model=chosen_model,
        ollama_url=chosen_url,
        output_dir=args.output_dir,
    )
