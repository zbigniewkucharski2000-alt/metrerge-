import json
import math
import os
import re
import subprocess
import tempfile
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytesseract
import requests
from PIL import Image
from pywebpush import WebPushException, webpush

IMGW_URL = "https://modele.imgw.pl/wp-content/uploads/production/prognozy_wideo/merge/MERGE.mp4"
SCAN_STEPS = 49
HORIZON_MIN = 480
WARSAW_TZ = ZoneInfo("Europe/Warsaw")

SUPABASE_URL = os.environ["SUPABASE_URL"].strip().rstrip("/")
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_KEY"].strip()
VAPID_PRIVATE_KEY = os.environ["VAPID_PRIVATE_KEY"].strip()
VAPID_EMAIL = os.environ.get("VAPID_EMAIL", "mailto:alert@example.com").strip()

CITY_POINTS = [
    (54.3520, 18.6466, 0.460, 0.233), (54.1941, 16.1715, 0.264, 0.246),
    (53.7784, 20.4801, 0.601, 0.263), (54.1115, 22.9308, 0.799, 0.227),
    (53.4285, 14.5528, 0.135, 0.314), (53.1235, 18.0084, 0.409, 0.354),
    (53.0138, 18.5984, 0.456, 0.367), (53.1325, 23.1688, 0.818, 0.343),
    (52.7325, 15.2369, 0.189, 0.400), (52.4064, 16.9252, 0.323, 0.445),
    (52.2297, 21.0122, 0.646, 0.467), (51.9356, 15.5062, 0.212, 0.506),
    (51.7592, 19.4560, 0.523, 0.527), (51.2465, 22.5684, 0.768, 0.592),
    (51.1079, 17.0385, 0.333, 0.614), (50.8661, 20.6286, 0.616, 0.644),
    (50.6751, 17.9213, 0.403, 0.669), (50.2649, 19.0238, 0.490, 0.722),
    (50.0647, 19.9450, 0.563, 0.747), (50.0412, 21.9991, 0.726, 0.750),
    (49.2992, 19.9496, 0.563, 0.844),
]

SNOW_PALETTE = [
    (1, "Bardzo słaby śnieg", (244, 216, 238)), (2, "Słaby śnieg", (223, 178, 217)),
    (3, "Umiarkowany śnieg", (201, 138, 195)),  (4, "Dość silny śnieg", (176, 97, 172)),
    (5, "Silny śnieg", (148, 57, 149)),         (6, "Śnieżyca", (114, 22, 122)),
]

RAIN_PALETTE = [
    (1, "Słaby deszcz", (24, 178, 245)),       (2, "Słaby deszcz", (22, 135, 240)),
    (3, "Deszcz", (20, 92, 235)),              (4, "Umiarkowany deszcz", (16, 48, 224)),
    (5, "Silniejszy deszcz", (245, 198, 20)),  (6, "Silny deszcz", (242, 128, 15)),
    (7, "Bardzo silny deszcz", (220, 42, 15)), (8, "Ulewa", (162, 18, 12)),
    (9, "Nawałnica / Burza", (102, 52, 18)),
]

# Dopasowanie transformacji afinicznej (lat, lon -> nx, ny)
_A = np.array([[1.0, lon, lat] for lat, lon, _, _ in CITY_POINTS])
_ax, _, _, _ = np.linalg.lstsq(_A, np.array([nx for _, _, nx, _ in CITY_POINTS]), rcond=None)
_ay, _, _, _ = np.linalg.lstsq(_A, np.array([ny for _, _, _, ny in CITY_POINTS]), rcond=None)
_DET = _ax[1] * _ay[2] - _ax[2] * _ay[1]


def lat_lon_to_norm(lat, lon):
    return float(_ax[0] + _ax[1] * lon + _ax[2] * lat), float(_ay[0] + _ay[1] * lon + _ay[2] * lat)


def norm_to_lat_lon(nx, ny):
    dx, dy = nx - _ax[0], ny - _ay[0]
    lon = (dx * _ay[2] - dy * _ax[2]) / _DET
    lat = (_ax[1] * dy - _ay[1] * dx) / _DET
    return float(lat), float(lon)


def haversine_km(lat1, lon1, lat2, lon2):
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def is_ui_mask(nx, ny):
    return (nx < 0.36 and ny < 0.145) or (nx > 0.56 and ny < 0.135) or (nx < 0.46 and ny > 0.765) or ny > 0.95 or nx < 0.025


def classify_pixel(r, g, b):
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 55 or (mx - mn) < 14:
        return None
    if g > r + 4 and g > b + 4:
        return None

    best, best_d = None, 1e9
    if r > g + 9 and b > g + 5:
        for lvl, lbl, (pr, pg, pb) in SNOW_PALETTE:
            d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
            lim = 34 ** 2 if lvl == 1 else 46 ** 2
            if d < lim and d < best_d:
                best_d, best = d, ("snow", lvl, lbl)

    for lvl, lbl, (pr, pg, pb) in RAIN_PALETTE:
        if lvl == 9 and not (r > g + 18 and r > b + 28):
            continue
        if lvl <= 4 and not (b > r + 25):
            continue
        if 5 <= lvl <= 8 and not (r > b + 45):
            continue
        d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
        lim = 36 ** 2 if lvl == 9 else 48 ** 2
        if d < lim and d < best_d:
            best_d, best = d, ("rain", lvl, lbl)

    return best


def extract_frames(mp4_path, out_dir):
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", mp4_path
    ]).decode().strip()
    dur = max(1.0, float(probe))
    fps = SCAN_STEPS / dur
    subprocess.run([
        "ffmpeg", "-y", "-i", mp4_path,
        "-vf", f"fps={fps:.4f},scale=600:600",
        "-vframes", str(SCAN_STEPS),
        os.path.join(out_dir, "frame_%02d.png")
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    files = sorted(f for f in os.listdir(out_dir) if f.endswith(".png"))
    return [np.array(Image.open(os.path.join(out_dir, f)).convert("RGB")) for f in files]


def ocr_start_clock(frame0):
    h, w, _ = frame0.shape
    crop = frame0[int(h * 0.048):int(h * 0.116), int(w * 0.79):int(w * 0.965)]
    gray = (0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2])
    bw = Image.fromarray(np.where(gray < 155, 0, 255).astype(np.uint8)).resize((crop.shape[1] * 3, crop.shape[0] * 3))
    txt = pytesseract.image_to_string(bw, config="--psm 7 -c tessedit_char_whitelist=0123456789:")
    m = re.search(r"([01]?\d|2[0-3]):([0-5]\d)", txt)
    now = datetime.now(WARSAW_TZ)
    if m:
        return int(m.group(1)), int(m.group(2))
    return now.hour, (now.minute // 10) * 10


def scan_for_user(frames, user):
    lat, lon, rad = user["lat"], user["lon"], user["radius_km"]
    cx_n, cy_n = lat_lon_to_norm(lat, lon)
    pn_x, pn_y = lat_lon_to_norm(lat + rad / 111.2, lon)
    pe_x, pe_y = lat_lon_to_norm(lat, lon + rad / (111.32 * math.cos(math.radians(lat))))

    W = H = 600
    cx, cy = cx_n * W, cy_n * H
    rx = max(4.0, math.hypot((pe_x - cx_n) * W, (pe_y - cy_n) * H))
    ry = max(4.0, math.hypot((pn_x - cx_n) * W, (pn_y - cy_n) * H))

    x0, x1 = max(0, int(cx - rx)), min(W - 1, int(cx + rx))
    y0, y1 = max(0, int(cy - ry)), min(H - 1, int(cy + ry))

    # Wstępna lista współrzędnych wewnątrz okręgu (co 2 px)
    coords = []
    for py in range(y0, y1 + 1, 2):
        for px in range(x0, x1 + 1, 2):
            if ((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1.0:
                nx, ny = px / W, py / H
                if not is_ui_mask(nx, ny):
                    glat, glon = norm_to_lat_lon(nx, ny)
                    coords.append((py, px, haversine_km(lat, lon, glat, glon)))

    hits = []
    n_frames = max(1, len(frames) - 1)
    for i, fr in enumerate(frames):
        offset_min = round((i / n_frames) * HORIZON_MIN)
        if offset_min > user["alert_horizon_min"]:
            break

        hit_cnt, max_lvl, dom_type, dom_lbl, min_dist = 0, 0, None, "", 999.0
        for py, px, d_km in coords:
            r, g, b = int(fr[py, px, 0]), int(fr[py, px, 1]), int(fr[py, px, 2])
            res = classify_pixel(r, g, b)
            if not res:
                continue
            ptype, lvl, lbl = res
            if ptype == "rain" and not user["watch_rain"]:
                continue
            if ptype == "snow" and not user["watch_snow"]:
                continue
            if lvl < user["min_intensity"]:
                continue
            hit_cnt += 1
            if lvl > max_lvl:
                max_lvl, dom_type, dom_lbl = lvl, ptype, lbl
            if d_km < min_dist:
                min_dist = d_km

        if hit_cnt >= 3:
            hits.append({"offset": offset_min, "type": dom_type, "level": max_lvl, "label": dom_lbl, "dist": round(min_dist)})

    return hits


def is_quiet_hour(now_local, q_start, q_end):
    h = now_local.hour
    if q_start == q_end:
        return False
    return (h >= q_start or h < q_end) if q_start > q_end else (q_start <= h < q_end)


def fmt_clock(start_h, start_m, offset):
    tot = (start_h * 60 + start_m + offset) % 1440
    return f"{tot // 60:02d}:{tot % 60:02d}"


def sb_headers():
    headers = {"apikey": SUPABASE_KEY, "Content-Type": "application/json"}
    if SUPABASE_KEY.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {SUPABASE_KEY}"
    return headers


def update_user_state(uid, patch):
    requests.patch(f"{SUPABASE_URL}/rest/v1/subscriptions?id=eq.{uid}", headers=sb_headers(), json=patch, timeout=15)


def delete_subscription(uid):
    requests.delete(f"{SUPABASE_URL}/rest/v1/subscriptions?id=eq.{uid}", headers=sb_headers(), timeout=15)


def main():
    resp = requests.get(f"{SUPABASE_URL}/rest/v1/subscriptions?select=*", headers=sb_headers(), timeout=20)
    if not resp.ok:
        print(f"Supabase HTTP {resp.status_code}: {resp.text}")
    resp.raise_for_status()
    users = resp.json()
    if not users:
        print("Brak subskrybentów.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        mp4_path = os.path.join(tmp, "MERGE.mp4")
        with requests.get(IMGW_URL, stream=True, timeout=45) as r:
            r.raise_for_status()
            with open(mp4_path, "wb") as f:
                for chunk in r.iter_content(65536):
                    f.write(chunk)

        frames = extract_frames(mp4_path, tmp)
        start_h, start_m = ocr_start_clock(frames[0])
        now_local = datetime.now(WARSAW_TZ)
        now_iso = now_local.isoformat()

        for u in users:
            # Ręczny test powiadomień z aplikacji (omija pogodę, ciszę nocną i cooldown)
            if u.get("test_requested"):
                test_payload = {
                    "title": "🧪 Test Radar MERGE działa!",
                    "body": f"Chmura → telefon OK ({now_local.strftime('%H:%M')}) · Promień: {u['radius_km']} km",
                    "tag": "merge-radar-test",
                }
                try:
                    webpush(
                        subscription_info={
                            "endpoint": u["endpoint"],
                            "keys": {"p256dh": u["p256dh"], "auth": u["auth"]},
                        },
                        data=json.dumps(test_payload),
                        vapid_private_key=VAPID_PRIVATE_KEY,
                        vapid_claims={"sub": VAPID_EMAIL},
                    )
                    update_user_state(u["id"], {"test_requested": False})
                    print(f"[{u['id']}] Wysłano testowy Push.")
                except WebPushException as ex:
                    print(f"[{u['id']}] Błąd testowego Push: {ex}")
                    if ex.response is not None and ex.response.status_code in (404, 410):
                        delete_subscription(u["id"])
                        continue

            hits = scan_for_user(frames, u)

            if not hits:
                streak = u["clear_streak"] + 1
                patch = {"clear_streak": streak}
                if streak >= 2 and u["active_episode"]:
                    patch.update({"active_episode": False, "last_peak_level": 0, "final_warning_sent": False})
                update_user_state(u["id"], patch)
                continue

            first = hits[0]
            peak = max(hits, key=lambda x: x["level"])
            last = hits[-1]

            quiet = is_quiet_hour(now_local, u["quiet_start"], u["quiet_end"])
            if quiet and not (u["override_storm"] and peak["level"] >= 6):
                continue

            reason = None
            new_final_sent = u["final_warning_sent"]

            if not u["active_episode"]:
                reason = "new"
            elif peak["level"] >= u["last_peak_level"] + 2 and peak["level"] >= 5:
                reason = "escalation"
            elif u["final_warning_min"] > 0 and not u["final_warning_sent"] and first["offset"] <= u["final_warning_min"]:
                reason = "final"
                new_final_sent = True
            elif u["cooldown_min"] > 0 and u["last_alert_at"]:
                last_dt = datetime.fromisoformat(u["last_alert_at"])
                if (now_local - last_dt.astimezone(WARSAW_TZ)) >= timedelta(minutes=u["cooldown_min"]):
                    reason = "cooldown"

            if not reason:
                update_user_state(u["id"], {"clear_streak": 0})
                continue

            icon = "❄️" if peak["type"] == "snow" else ("⛈️" if peak["level"] >= 6 else "🌧️")
            t_start = fmt_clock(start_h, start_m, first["offset"])
            t_end = fmt_clock(start_h, start_m, last["offset"])

            prefix = {"new": "Zbliża się opad", "escalation": "⚠️ Wzmocnienie opadu", "final": "Za chwilę opad", "cooldown": "Aktualizacja radaru"}[reason]
            payload = {
                "title": f"{icon} {prefix}: {peak['label']} ({t_start})",
                "body": f"Okno: {t_start}–{t_end} · Odległość: {first['dist']} km · Max siła: {peak['level']}/9",
                "tag": "merge-radar-alert"
            }

            try:
                webpush(
                    subscription_info={"endpoint": u["endpoint"], "keys": {"p256dh": u["p256dh"], "auth": u["auth"]}},
                    data=json.dumps(payload),
                    vapid_private_key=VAPID_PRIVATE_KEY,
                    vapid_claims={"sub": VAPID_EMAIL},
                )
                update_user_state(u["id"], {
                    "active_episode": True,
                    "clear_streak": 0,
                    "last_alert_at": now_iso,
                    "last_peak_level": max(u["last_peak_level"], peak["level"]),
                    "final_warning_sent": new_final_sent or (u["final_warning_min"] > 0 and first["offset"] <= u["final_warning_min"]),
                })
            except WebPushException as ex:
                if ex.response is not None and ex.response.status_code in (404, 410):
                    delete_subscription(u["id"])  # Użytkownik odinstalował PWA


if __name__ == "__main__":
    main()
