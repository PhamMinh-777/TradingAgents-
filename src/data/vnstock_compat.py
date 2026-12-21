"""Compatibility and provider-credential validation across vnstock 5.x and 6.x."""
from __future__ import annotations

import importlib.metadata as metadata
import os
from typing import Iterable, List, Optional, Tuple

from dotenv import load_dotenv

V6_ROUTE_PROVIDERS = {
    "ohlcv": ("fhsc",),
    "fundamentals": ("fhsc",),
    "events": ("fhsc", "ssi"),
}

V6_PROVIDER_ENV_KEYS = {
    "fhsc": ("FHSC_API_KEY",),
    "ssi": ("SSI_API_KEY", "SSI_API_SECRET"),
    "dnse": ("DNSE_API_KEY", "DNSE_API_SECRET"),
    "tcbs": ("TCBS_API_KEY",),
}


def _has_real_value(val: Optional[str]) -> bool:
    if not val:
        return False
    cleaned = val.strip().lower()
    if len(cleaned) < 8:
        return False
    placeholders = ("your_", "_here", "placeholder", "example", "changeme", "xxx")
    return not any(tok in cleaned for tok in placeholders)


def vnstock_major_version() -> Tuple[int, str]:
    """Return (major_version, full_version_string) of installed vnstock, or (0, 'not_installed')."""
    try:
        ver = metadata.version("vnstock")
    except metadata.PackageNotFoundError:
        return 0, "not_installed"
    head = ver.split(".")[0].strip()
    return (int(head) if head.isdigit() else 5), ver


def configured_v6_providers(candidates: Iterable[str]) -> List[str]:
    """Return v6 providers that have credentials either in .env/os.environ or vnstock_oapi store."""
    load_dotenv()
    ready: List[str] = []
    oapi_has_key = None
    try:
        from vnstock import _oapi  # type: ignore
        oapi_has_key = _oapi.has_key
    except Exception:
        oapi_has_key = None

    for prov in candidates:
        keys = V6_PROVIDER_ENV_KEYS.get(prov, ())
        env_ok = bool(keys) and all(_has_real_value(os.getenv(k)) for k in keys)
        store_ok = False
        if oapi_has_key is not None:
            try:
                store_ok = bool(oapi_has_key(prov))
            except Exception:
                store_ok = False
        if env_ok or store_ok:
            ready.append(prov)
    return ready


def resolve_provider(
    route_kind: str,
    requested: Optional[str] = "kbs",
    fallbacks: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return ordered list of effective provider names for vnstock 5.x or 6.x.

    Raises RuntimeError with an explicit diagnostic if vnstock 6.x is active without
    required broker Open API credentials (preventing silent empty-DataFrame failures).
    """
    major, ver = vnstock_major_version()
    ordered: List[str] = []
    for item in [requested, *(fallbacks or ())]:
        if item:
            name = str(item).strip().lower()
            if name and name not in ordered:
                ordered.append(name)

    if major < 6:
        return ordered or ["kbs"]

    allowed = V6_ROUTE_PROVIDERS.get(route_kind, ("fhsc",))
    explicit_v6 = [s for s in ordered if s in allowed]
    ready = configured_v6_providers(explicit_v6 or allowed)
    if ready:
        return ready

    needed = ", ".join(
        f"{p} ({' + '.join(V6_PROVIDER_ENV_KEYS.get(p, ()))})" for p in allowed
    )
    raise RuntimeError(
        f"vnstock {ver} dropped legacy '{'/'.join(ordered)}' providers on '{route_kind}' "
        f"and requires authenticated broker Open API credentials for: {needed}. "
        "Configure the provider key via `vnstock keys` / `.env`, or run collection under "
        "a vnstock 5.x environment where KBS/VCI are supported with VNSTOCK_API_KEY."
    )
