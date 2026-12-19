"""FogPace Backend (combined module: station fetcher, service glue, and FastAPI app).

Boundary (Backend B):
- Station fetcher: network I/O, retries, partial-source degradation, input validation.
- Service glue: reads/writes plain rows from the store (D) and calls pure functions
  in fogpace_core (C) with plain dicts, with thread-safe caching and deduplicated alerts.
- FastAPI app: JWT role checks, request validation, HTTP endpoints, and error contract.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib import resources
import json
import math
import os
import threading
import time
from typing import Literal, Optional
import uuid
import weakref
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import httpx
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from fogpace_core import (
    band_to_vis_m,
    explain,
    fuse,
    hazard,
    live_alert,
    nudge,
    roster as core_roster,
    safe_pace,
    zones,
)

from . import live, zones_api
from .auth import require
from .store import make_store

# =============================================================================
# 1. Station fetcher (EventBridge, every 15 min)
# =============================================================================

WEATHER = "https://api.open-meteo.com/v1/forecast"
AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"

# Physical sanity bounds for meteorological inputs passed into the core engine.
MAX_VIS_M = 100_000.0
MAX_PM25 = 2_000.0
MAX_RETRIES = 2
RETRY_BACKOFF_S = 0.5


def load_stations():
    path = os.getenv("STATIONS_FILE")
    if path:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    with resources.files("app").joinpath("stations.json").open(encoding="utf-8") as f:
        return json.load(f)


def _valid_float(value, lo, hi):
    """Return a finite float within [lo, hi], or None if invalid/missing."""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v < lo or v > hi:
        return None
    return v


def _get_json_with_retry(client, url, params, retries=MAX_RETRIES):
    """GET JSON with small linear backoff for transient network/5xx errors."""
    last_exc = None
    for attempt in range(retries + 1):
        try:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()
        except (httpx.RequestError, httpx.HTTPStatusError, ValueError) as exc:
            last_exc = exc
            # Do not retry client errors (4xx except 429 rate limit).
            if (
                isinstance(exc, httpx.HTTPStatusError)
                and 400 <= exc.response.status_code < 500
                and exc.response.status_code != 429
            ):
                raise
            if attempt < retries:
                time.sleep(RETRY_BACKOFF_S * (attempt + 1))
    raise last_exc


def fetch_station(client, st):
    """Fetch weather + air quality for one station.

    Partial degradation: if air quality fails, still return validated visibility
    and humidity with pm25=None so fog detection keeps running.
    """
    coords = {"latitude": st["lat"], "longitude": st["lng"]}
    w_payload = _get_json_with_retry(
        client, WEATHER, {**coords, "current": "visibility,relative_humidity_2m"}
    )
    w = w_payload.get("current") or {}

    pm25 = None
    try:
        a_payload = _get_json_with_retry(client, AIR, {**coords, "current": "pm2_5"})
        a = a_payload.get("current") or {}
        pm25 = _valid_float(a.get("pm2_5"), 0.0, MAX_PM25)
    except Exception:
        # Air quality outage must not drop visibility/humidity observations.
        pm25 = None

    return {
        "vis_m": _valid_float(w.get("visibility"), 0.0, MAX_VIS_M),
        "rh": _valid_float(w.get("relative_humidity_2m"), 0.0, 100.0),
        "pm25": pm25,
        "ts": time.time(),
    }


def _fetch_safe(client, st):
    try:
        return st, fetch_station(client, st)
    except Exception:  # one station down must not stop the others
        return st, None


def run_station_fetcher(store, client=None, stations=None):
    """Fetch latest station observations and write validated rows to the store."""
    stations = stations or load_stations()
    if not stations:
        return 0
    own = client is None
    client = client or httpx.Client(timeout=12)
    written = 0
    try:
        with ThreadPoolExecutor(max_workers=min(8, len(stations))) as pool:
            results = list(pool.map(lambda st: _fetch_safe(client, st), stations))
        fallback_now = time.time()
        for st, obs in results:
            if obs and obs["vis_m"] is not None:
                ts = obs.get("ts", fallback_now)
                store.put_station_obs(st["station_id"], obs["vis_m"], obs["rh"], obs["pm25"], ts)
                written += 1
    finally:
        if own:
            client.close()
    return written


# =============================================================================
# 2. Service glue (Store <-> fogpace_core)
# =============================================================================

TZ = ZoneInfo(os.getenv("FOGPACE_TZ", "Asia/Kolkata"))
STATION_KM_DEFAULT = 5.0  # demo: stations are assumed near their junctions

# Key cache by WeakKeyDictionary when possible so recycled object ids never collide.
_CACHE_LOCK = threading.Lock()
_STORE_CACHES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_ID_FALLBACK_CACHE: dict = {}


def local_hour(now):
    return datetime.fromtimestamp(now, TZ).hour


def _cache_bucket(store):
    try:
        return _STORE_CACHES.setdefault(store, {})
    except TypeError:
        return _ID_FALLBACK_CACHE.setdefault(id(store), {})


def _cached(store, kind, ttl, loader):
    with _CACHE_LOCK:
        bucket = _cache_bucket(store)
        hit = bucket.get(kind)
        if hit and time.monotonic() < hit[0]:
            return hit[1]
    val = loader()
    if val:
        with _CACHE_LOCK:
            _cache_bucket(store)[kind] = (time.monotonic() + ttl, val)
    return val


def _invalidate(store, kind):
    with _CACHE_LOCK:
        _cache_bucket(store).pop(kind, None)


def cached_junctions(store, ttl=300):
    return _cached(store, "junctions", ttl, store.list_junctions)


def haversine_km(lat1, lng1, lat2, lng2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lng2 - lng1) / 2) ** 2
    )
    a = min(1.0, max(0.0, a))
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def nearest_junction(store, lat, lng):
    juncs = cached_junctions(store)
    if not juncs:
        raise ValueError("No junctions available")
    return min(juncs, key=lambda j: haversine_km(lat, lng, j["lat"], j["lng"]))


def station_for(store, junction, now, obs_cache=None):
    sid = junction["station_id"]
    if obs_cache is not None and sid in obs_cache:
        obs = obs_cache[sid]
    else:
        obs = store.latest_station(sid)
        if obs_cache is not None:
            obs_cache[sid] = obs
    if not obs:
        return None
    if "station_km" in junction and junction["station_km"] is not None:
        dist_km = junction["station_km"]
    elif "station_lat" in obs and "station_lng" in obs:
        dist_km = haversine_km(junction["lat"], junction["lng"], obs["station_lat"], obs["station_lng"])
    else:
        dist_km = STATION_KM_DEFAULT
    return {
        "vis_m": obs["vis_m"],
        "rh": obs["rh"],
        "pm25": obs["pm25"],
        "dist_km": dist_km,
        "age_s": max(0.0, now - obs["ts"]),
    }


def fuse_junction(store, junction, now=None, obs_cache=None):
    now = time.time() if now is None else now
    reports = store.live_reports(junction["junction_id"], now)
    station = station_for(store, junction, now, obs_cache=obs_cache)
    state = fuse(reports, station)
    provenance = "live" if state["confidence"] == "ok" else "estimate"
    return {
        **state,
        "pm25": station["pm25"] if station else None,
        "n_reports": len(reports),
        "oldest_report_s": max((r.get("age_s", 0.0) for r in reports), default=None),
        "station_km": station["dist_km"] if station else None,
        "provenance": provenance,
    }


def _compute_fresh_state(store, junction, now, hour, obs_cache=None):
    st = fuse_junction(store, junction, now, obs_cache=obs_cache)
    st["score"] = hazard(st, [hour], now_hour=hour)[0]
    return st


def state_for(store, junction, now=None, obs_cache=None):
    """Saved junction state, or a fresh one (fused + scored) if the fusion job has not run yet."""
    st = store.get_junction_state(junction["junction_id"])
    if st:
        return st
    t = time.time() if now is None else now
    return _compute_fresh_state(store, junction, t, local_hour(t), obs_cache=obs_cache)


def states_for_all(store, junctions, now=None, ttl=15):
    """Load all junction states in 1 batch read (with a short warm-container cache)."""
    def load():
        saved = store.list_junction_states()
        t = time.time() if now is None else now
        hour = local_hour(t)
        obs_cache, out = {}, {}
        for j in junctions:
            jid = j["junction_id"]
            st = saved.get(jid)
            if not st:
                st = _compute_fresh_state(store, j, t, hour, obs_cache=obs_cache)
            out[jid] = st
        return out

    return load() if now is not None else _cached(store, "states", ttl, load)


def run_fusion(store, now=None):
    """Fusion job (every 5 min): writes junction_state and raises deduplicated live alerts.

    Returns the number of junctions processed so callers do not inspect store internals.
    """
    _invalidate(store, "states")
    now = time.time() if now is None else now
    hour = local_hour(now)
    junctions = cached_junctions(store)
    obs_cache = {}

    # Pre-load roster/officers/alerts once per fusion cycle instead of once per junction.
    latest_roster = store.latest_roster()
    officers = store.list_officers() if latest_roster is not None else []
    existing_alerts = store.list_alerts() if latest_roster is not None else []
    open_alert_jids = {a["junction_id"] for a in existing_alerts if a["status"] == "pending"}
    busy_officers = {
        x
        for a in existing_alerts
        if a["status"] == "pending"
        for x in (a["swap"]["out"], a["swap"]["in"])
    }

    for j in junctions:
        jid = j["junction_id"]
        st = _compute_fresh_state(store, j, now, hour, obs_cache=obs_cache)
        st["updated_at"] = now
        store.put_junction_state(jid, st)
        if latest_roster is not None and jid not in open_alert_jids:
            out = live_alert(
                latest_roster,
                {"junction_id": jid, "band": st["band"], "confidence": st["confidence"]},
                officers=officers,
                exclude=busy_officers,
            )
            if out:
                swap = out["swap"]
                store.put_alert(jid, st["band"], swap)
                # Update in-run tracking so the same officer cannot be double-booked
                # in two junction alerts created during the same fusion pass.
                open_alert_jids.add(jid)
                busy_officers.add(swap["out"])
                busy_officers.add(swap["in"])

    return len(junctions)


def slot_hour(slot):
    if not isinstance(slot, str) or ":" not in slot:
        raise ValueError(f"Invalid slot format: {slot!r} (expected HH:MM)")
    h_str, m_str = slot.split(":", 1)
    h, m = int(h_str), int(m_str)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Slot out of range: {slot!r}")
    return h


def junction_scores(store, slots, now=None):
    t = time.time() if now is None else now
    hour = local_hour(t)
    hours = [slot_hour(s) for s in slots]
    junctions = cached_junctions(store)
    # Only bypass the warm-container cache when an explicit timestamp is supplied.
    states = states_for_all(store, junctions, now=now)
    return {j["junction_id"]: hazard(states[j["junction_id"]], hours, now_hour=hour) for j in junctions}


def _why(st, n_by_class, station, parts):
    """Build a concise explanation sentence from core engine output and report counts."""
    if isinstance(parts, dict) and parts.get("summary"):
        return parts["summary"]
    band = st["band"].replace("_", " ")
    n = sum(n_by_class.values())
    if st["band"] == "none":
        base = "No fog is reported here" + (f" ({n} fresh rider report{'s' if n != 1 else ''})." if n else ".")
    else:
        worst = next((k for k in ("lt50", "lt200", "clear") if n_by_class.get(k)), None)
        who = (
            f"{n} rider report{'s' if n != 1 else ''} "
            f"(lowest: {worst.replace('lt', '<') + ' m' if worst and worst != 'clear' else 'clear'})"
            if n
            else "Weather station data only"
        )
        base = f"{band.capitalize()} fog: {who}"
        if station and station.get("rh") is not None:
            base += f", humidity {round(station['rh'])}%"
        base += "."
    pm = st.get("pm25")
    if pm is not None and pm >= 90:
        base += f" Air is also polluted (PM2.5 {round(pm)})."
    return base


def get_junction_detail(store, jid, now=None, ahead=6):
    """Everything the map card shows for one junction."""
    t = time.time() if now is None else now
    j = next((x for x in cached_junctions(store) if x["junction_id"] == jid), None)
    if j is None:
        return None
    st = state_for(store, j, t)
    hour = local_hour(t)
    hours = [(hour + i) % 24 for i in range(ahead + 1)]
    scores = hazard(st, hours, now_hour=hour)
    parts = explain(st, hour, now_hour=hour)
    reps = sorted(store.live_reports(jid, t), key=lambda r: r.get("age_s", 0.0))
    by_class = {}
    for r in reps:
        cls = r["vis_class"]
        by_class[cls] = by_class.get(cls, 0) + 1
    station = station_for(store, j, t)
    pace = safe_pace(band_to_vis_m(st["band"]))
    posted = []
    ro = store.latest_roster()
    if ro:
        names = {o["id"]: o["name"] for o in store.list_officers()}
        rows = ro.get("assignments") or ro.get("partial_assignments") or []
        posted = [
            {
                "slot": a["slot"],
                "officer_id": a["officer_id"],
                "name": names.get(a["officer_id"]),
                "fitness": a.get("fitness"),
            }
            for a in rows
            if a["junction_id"] == jid
        ]
    return {
        "id": jid,
        "name": j["name"],
        "band": st["band"],
        "label": st["label"],
        # Keep the headline hazard aligned with forecast[0] for the current hour.
        "hazard": scores[0] if scores else st.get("score"),
        "pm25": st.get("pm25"),
        "provenance": st["provenance"],
        "why": _why(st, by_class, station, parts),
        "parts": parts,
        "reports": {
            "total": len(reps),
            "by_class": by_class,
            "recent": [{"vis_class": r["vis_class"], "age_s": round(r.get("age_s", 0.0))} for r in reps[:5]],
        },
        "station": None
        if not station
        else {
            "id": j["station_id"],
            "km": station["dist_km"],
            "vis_m": station["vis_m"],
            "rh": station["rh"],
            "pm25": station["pm25"],
            "age_s": round(station["age_s"]),
        },
        "forecast": [{"hour": h, "hazard": s} for h, s in zip(hours, scores)],
        "safe_pace": pace,
        "posted": posted,
    }


# =============================================================================
# 3. FastAPI application
# =============================================================================

app = FastAPI(title="FogPace API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
store = make_store()
app.include_router(zones_api.router)
app.include_router(live.router)
SPEED_STOPPED_KMH = 5.0
MAX_REPORT_SKEW_S = 300.0  # reject client timestamps far in the past or future


def coarse(x, step=0.005):
    """Round a coordinate to a ~500 m grid so a stored report cannot pinpoint a rider."""
    return round(round(x / step) * step, 3)


def _clamp(val, lo, hi):
    return min(hi, max(lo, val))


def _check_report_ts(ts_str):
    """Validate optional ISO-8601 report timestamp is parseable and reasonably fresh."""
    if ts_str is None:
        return
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(400, "Invalid timestamp format (expected ISO-8601)")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    skew = abs(time.time() - dt.timestamp())
    if skew > MAX_REPORT_SKEW_S:
        raise HTTPException(400, "Report timestamp is too old or too far in the future")


# Errors follow the contract: {error, message} with 400, 401 or 403.
@app.exception_handler(StarletteHTTPException)
async def http_err(_, exc):
    return JSONResponse(
        {
            "error": {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found"}.get(
                exc.status_code, "error"
            ),
            "message": str(exc.detail),
        },
        status_code=exc.status_code,
    )


@app.exception_handler(RequestValidationError)
async def val_err(_, exc):
    return JSONResponse({"error": "bad_request", "message": str(exc.errors()[0]["msg"])}, status_code=400)


class ReportIn(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    vis_class: Literal["clear", "lt200", "lt50"]
    speed_kmh: float = Field(ge=0)
    ts: Optional[str] = None


class RosterIn(BaseModel):
    slots: list[str] = Field(min_length=1)
    officer_ids: list[str] = Field(min_length=1)
    weights: Optional[dict[str, float]] = None
    tier_overrides: Optional[dict[str, Literal["standard", "sensitive", "restricted"]]] = None
    officer_weights: Optional[dict[str, Optional[dict[str, float]]]] = None  # per officer, request only
    include_stability: bool = True
    city: Optional[str] = None  # a city id from /zones/cities; empty = the live Bengaluru data


WEIGHT_KEYS = {"age", "health", "skill", "freshness"}


def check_weights(w):
    """Validate weights: known keys, finite numbers in 0..1, at least one above 0."""
    if w is None:
        return None
    if not w or set(w) - WEIGHT_KEYS:
        raise ValueError("weights may only contain age, health, skill, freshness")
    if any(not math.isfinite(v) or v < 0 or v > 1 for v in w.values()):
        raise ValueError("each weight must be a finite number between 0 and 1")
    if sum(w.values()) <= 0:
        raise ValueError("at least one weight must be above 0")
    return w


class OfficerWeightsIn(BaseModel):
    weights: Optional[dict[str, float]] = None  # null clears the officer's own weights


class DecisionIn(BaseModel):
    action: Literal["approve", "dismiss"]


@app.get("/")
def root():
    return {"service": "FogPace API", "status": "ok", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reports", status_code=202)
def post_report(r: ReportIn, _=Depends(require("rider"))):
    if r.speed_kmh > SPEED_STOPPED_KMH:  # server-side check of the 'only when stopped' rule
        raise HTTPException(400, "Reports are accepted only when stopped")
    _check_report_ts(r.ts)
    try:
        j = nearest_junction(store, r.lat, r.lng)
    except ValueError as e:
        raise HTTPException(400, str(e))
    rid, exp = store.put_report(
        j["junction_id"],
        r.vis_class,
        lat=_clamp(coarse(r.lat), -90.0, 90.0),
        lng=_clamp(coarse(r.lng), -180.0, 180.0),
    )
    return {"report_id": rid, "expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(exp))}


@app.get("/rider/advice")
def rider_advice(
    lat: float = Query(ge=-90, le=90),
    lng: float = Query(ge=-180, le=180),
    speed_kmh: float = Query(0, ge=0),
    _=Depends(require("rider")),
):
    try:
        j = nearest_junction(store, lat, lng)
    except ValueError as e:
        raise HTTPException(400, str(e))
    st = state_for(store, j)
    pace = safe_pace(band_to_vis_m(st["band"]))
    kmh = nudge(pace["max_kmh"], speed_kmh)
    if pace["hold"]:
        note = "Very dense fog: hold if you can do so safely. ETA is uncertain."
    elif st["band"] == "none":
        note = "No fog reported near you."
    else:
        band_txt = st["band"].replace("_", " ").title()
        label_txt = st["label"].replace("_", "/")
        note = f"{band_txt} {label_txt} ahead; ETA includes a fog slowdown."
    return {
        "junction_id": j["junction_id"],
        "band": st["band"],
        "label": st["label"],
        "safe_pace_kmh": kmh,
        "hold": pace["hold"],
        "eta_note": note,
        "provenance": st["provenance"],
    }


@app.get("/rider/reports")
def rider_reports(_=Depends(require("rider"))):
    """Fog reports from the last 15 minutes: approximate location, level and age only. No rider IDs, no trails."""
    return store.recent_reports()


@app.get("/rider/junctions")
def rider_junctions(response: Response, _=Depends(require("rider"))):
    """Fog status per junction for the rider map. Aggregates only: no officers, no other riders."""
    response.headers["Cache-Control"] = "private, max-age=15"
    juncs = cached_junctions(store)
    states = states_for_all(store, juncs)
    return [
        {
            "id": j["junction_id"],
            "name": j["name"],
            "lat": j["lat"],
            "lng": j["lng"],
            "band": states[j["junction_id"]]["band"],
            "label": states[j["junction_id"]]["label"],
            "provenance": states[j["junction_id"]]["provenance"],
        }
        for j in juncs
    ]


@app.get("/junctions")
def junctions(response: Response, _=Depends(require("police"))):
    response.headers["Cache-Control"] = "private, max-age=15"
    juncs = cached_junctions(store)
    states = states_for_all(store, juncs)
    out = []
    for j in juncs:
        jid = j["junction_id"]
        st = states[jid]
        out.append(
            {
                "id": jid,
                "name": j["name"],
                "lat": j["lat"],
                "lng": j["lng"],
                "hazard": st["score"],
                "band": st["band"],
                "label": st["label"],
                "pm25": st.get("pm25"),
                "reports": st["n_reports"],
                "oldest_report_s": st["oldest_report_s"],
                "station_km": st["station_km"],
                "provenance": st["provenance"],
            }
        )
    return out


RIDER_CARD_KEYS = (
    "id",
    "name",
    "band",
    "label",
    "hazard",
    "pm25",
    "provenance",
    "why",
    "reports",
    "forecast",
    "safe_pace",
)


@app.get("/rider/junctions/{jid}/detail")
def rider_junction_detail(jid: str, _=Depends(require("rider"))):
    """Same card as the control room, minus officers and station details. Aggregates only."""
    d = get_junction_detail(store, jid)
    if d is None:
        raise HTTPException(404, "Unknown junction")
    out = {k: d[k] for k in RIDER_CARD_KEYS}
    out["reports"] = {
        "total": d["reports"]["total"],
        "by_class": d["reports"]["by_class"],
        "recent": d["reports"]["recent"][:3],
    }
    return out


@app.get("/junctions/{jid}/detail")
def junction_detail(jid: str, _=Depends(require("police"))):
    d = get_junction_detail(store, jid)
    if d is None:
        raise HTTPException(404, "Unknown junction")
    return d


@app.post("/roster")
def post_roster(body: RosterIn, _=Depends(require("police"))):
    if len(set(body.officer_ids)) != len(body.officer_ids):
        raise HTTPException(400, "Duplicate officer_ids are not allowed")
    if len(set(body.slots)) != len(body.slots):
        raise HTTPException(400, "Duplicate slots are not allowed")

    by_id = {o["id"]: o for o in store.list_officers()}
    unknown = [i for i in body.officer_ids if i not in by_id]
    if unknown:
        raise HTTPException(400, f"Unknown officer ids: {unknown}")

    requested_ids = set(body.officer_ids)
    unknown_ow = [i for i in (body.officer_weights or {}) if i not in requested_ids]
    if unknown_ow:
        raise HTTPException(400, f"officer_weights contains officers not in officer_ids: {unknown_ow}")

    officers = [by_id[i] for i in body.officer_ids]
    try:
        global_weights = check_weights(body.weights)
        ow = {k: check_weights(v) for k, v in (body.officer_weights or {}).items()}
        slot_hours = [slot_hour(s) for s in body.slots]
        if body.city and body.city != "bengaluru":
            try:
                scores = zones.city_scores(body.city, slot_hours)
            except KeyError:
                raise HTTPException(400, f"Unknown city: {body.city}")
        else:
            scores = junction_scores(store, body.slots)
        result = core_roster(
            officers,
            scores,
            body.slots,
            global_weights,
            body.tier_overrides,
            ow,
            include_stability=body.include_stability,
        )
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))
    rid = "r_" + uuid.uuid4().hex[:6]
    result = {"roster_id": rid, **result}
    store.put_roster(rid, result, time.time())
    return result


@app.get("/alerts")
def alerts(_=Depends(require("police"))):
    return [{k: a[k] for k in ("id", "junction_id", "band", "swap", "status")} for a in store.list_alerts()]


@app.post("/alerts/{alert_id}/decision")
def decide(alert_id: str, body: DecisionIn, _=Depends(require("police"))):
    a = store.get_alert(alert_id)
    if not a:
        raise HTTPException(400, "Unknown alert")
    if a["status"] != "pending":
        raise HTTPException(400, f"Alert already {a['status']}")
    status = "approved" if body.action == "approve" else "dismissed"
    store.update_alert(alert_id, status, time.time())
    return {"status": status}


@app.get("/officers")
def officers(_=Depends(require("police"))):
    return [
        {**{k: o[k] for k in ("id", "name", "tier", "skill", "exposure_today")}, "weights": o.get("weights")}
        for o in store.list_officers()
    ]


@app.put("/officers/{officer_id}/weights")
def set_officer_weights(officer_id: str, body: OfficerWeightsIn, _=Depends(require("police"))):
    """Save an officer's own fitness weights (their role changed). null clears them."""
    if officer_id not in {o["id"] for o in store.list_officers()}:
        raise HTTPException(400, "Unknown officer")
    try:
        w = check_weights(body.weights)
    except ValueError as e:
        raise HTTPException(400, str(e))
    o = store.set_officer_weights(officer_id, w)
    return {"id": officer_id, "weights": o.get("weights")}


@app.post("/internal/fusion")  # EventBridge-style trigger; Lambda handler in production
def fusion(_=Depends(require("police"))):
    count = run_fusion(store)
    return {"junctions": count}