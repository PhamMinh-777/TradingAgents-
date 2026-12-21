"""Phase 04 CLI: Run Controlled Multi-Agent Prototype on train/validation (never touches locked test)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.agents.orchestrator import MultiAgentPipeline
from src.agents.schemas import SPECIALIST_AGENTS
from src.data.phase02 import ZONE
from src.eventstudy.market import priors as event_study_priors, study as event_study_run
from src.features.pipeline import fit_scaler, targets, technical
from src.regime.causal import Detector
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR


def _load_extracted_signals(root: Path) -> pd.DataFrame | None:
    folder = root / "outputs" / "tables" / "phase03"
    if not folder.exists():
        return None
    frames = []
    for p in sorted(folder.glob("*.parquet")):
        if p.name.startswith("candidate_titles"):
            continue
        df = pd.read_parquet(p)
        if {"source_id", "evidence_time", "status"}.issubset(df.columns):
            frames.append(df)
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(subset=["source_id"], keep="last")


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
    start_date: str = "2025-01-01",
    end_date: str = "2025-12-31",
    step_sessions: int = 5,
    limit_dates: int | None = None,
    tickers: list[str] | None = None,
    export_phase05: bool = True,
    quiet: bool = False,
) -> dict[str, Any]:
    cfg = load_research_config()
    base = root / cfg["data"]["processed_dir"]
    all_tickers = cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]
    selected_tickers = tickers or all_tickers

    val_start = pd.Timestamp(cfg["dates"]["splits"]["validation"]["start"], tz=ZONE)
    test_start = pd.Timestamp(cfg["dates"]["splits"]["test"]["start"], tz=ZONE)
    req_start = pd.Timestamp(start_date, tz=ZONE)
    req_end = pd.Timestamp(end_date, tz=ZONE) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    if req_end >= test_start:
        raise ValueError("Phase 04 cannot run on locked test split (>= 2026-01-01)")
    if req_start < val_start:
        raise ValueError("Use validation split dates (>= 2025-01-01) for Phase 04 validation prototype")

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

    extracted_signals = _load_extracted_signals(root)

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

    pipeline = MultiAgentPipeline(cfg=cfg, prompts_root=root)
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
    val_targets["date_key"] = pd.to_datetime(val_targets["trade_date"]).dt.date
    target_map = {
        (r.ticker, r.date_key): r.label for r in val_targets.itertuples()
    }
    for rec in decisions:
        dkey = pd.Timestamp(rec["as_of"]).date()
        rec["realized_label"] = target_map.get((rec["ticker"], dkey))

    out_dir = root / "outputs" / "tables" / "phase04"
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
    total_agent_calls = len(decisions) * 4
    all_statuses = (
        [r["coordinator_audit_status"] for r in decisions]
        + [r["specialist_audit_statuses"][role] for r in decisions for role in SPECIALIST_AGENTS]
    )
    status_counts = pd.Series(all_statuses).value_counts().reindex(
        ["valid", "ungrounded_citation", "invalid_schema", "malformed_json"], fill_value=0
    )
    eval_df = dec_df.dropna(subset=["realized_label"])
    val_accuracy = float((eval_df["trend_class"] == eval_df["realized_label"]).mean()) if len(eval_df) else None

    summary = {
        "split": "validation",
        "start_decision_at": decision_dates[0].isoformat(),
        "end_decision_at": decision_dates[-1].isoformat(),
        "decision_sessions": len(decision_dates),
        "tickers": selected_tickers,
        "total_decisions": len(decisions),
        "total_llm_calls": total_agent_calls,
        "cache_hits": int(dec_df["cache_hits"].sum()),
        "total_input_tokens": int(dec_df["total_input_tokens"].sum()),
        "total_output_tokens": int(dec_df["total_output_tokens"].sum()),
        "total_latency_s": round(float(dec_df["total_latency_s"].sum()), 2),
        "api_cost_vnd": 0,
        "audit_status_counts": {k: int(v) for k, v in status_counts.items()},
        "valid_grounded_rate": round(float(status_counts["valid"] / total_agent_calls), 4),
        "ungrounded_citation_rate": round(float(status_counts["ungrounded_citation"] / total_agent_calls), 4),
        "invalid_schema_rate": round(float(status_counts["invalid_schema"] / total_agent_calls), 4),
        "malformed_json_rate": round(float(status_counts["malformed_json"] / total_agent_calls), 4),
        "predicted_class_distribution": dec_df["trend_class"].value_counts().to_dict(),
        "evaluated_decisions_with_realized_label": int(len(eval_df)),
        "diagnostic_validation_accuracy": round(val_accuracy, 4) if val_accuracy is not None else None,
    }
    (out_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame([
        {"metric": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}
        for k, v in summary.items()
    ]).to_csv(out_dir / "audit_summary.csv", index=False, encoding="utf-8-sig")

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
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print("PHASE04_SUMMARY:", json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2025-01-01", help="Validation start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2025-12-31", help="Validation end date (YYYY-MM-DD)")
    parser.add_argument("--step-sessions", type=int, default=5, help="Decision cadence in trading sessions")
    parser.add_argument("--limit-dates", type=int, default=None, help="Limit number of decision dates (0/None = all)")
    parser.add_argument("--tickers", nargs="*", default=None, help="Optional subset of approved HOSE tickers")
    parser.add_argument("--no-export-phase05", action="store_true", help="Do not export votes/calendar/risk parquets")
    parser.add_argument("--quiet", action="store_true", help="Reduce per-decision logging")
    args = parser.parse_args()
    run_phase04(
        start_date=args.start,
        end_date=args.end,
        step_sessions=args.step_sessions,
        limit_dates=args.limit_dates,
        tickers=args.tickers if args.tickers else None,
        export_phase05=not args.no_export_phase05,
        quiet=args.quiet,
    )
