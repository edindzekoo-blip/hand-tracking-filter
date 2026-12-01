"""
Hand Tracking Filter - Flying Love & High-FPS Async
Kontrol : [M] Mirror | [F] Fullscreen | [C] Ganti Kamera | [Q]/[ESC] Keluar

Gestur  :
  - Dua tangan membentuk HATI (jempol & telunjuk kedua tangan saling menempel) -> FLYING LOVE STREAM
  - Dua tangan terbuka (semua jari lurus)                                     -> EXTREME THUNDERSTORM
  - Satu tangan tanda "ROCK" (telunjuk + kelingking naik)                     -> CYBERPUNK LASER CLUB

Install :
  pip install opencv-python mediapipe numpy
  (kalau error di mediapipe, coba: pip install mediapipe==0.10.14)
"""

import math
import os
import random
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

# ----------------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------------
WINDOW_NAME = "Hand Tracking Filter - Flying Love & High-FPS Async"
RENDER_W, RENDER_H = 960, 540        # resolusi render (turunkan kalau masih lag)
MAX_CAMERAS = 4                      # jumlah index kamera yang dicoba saat tekan [C]

DISCO_COLORS = [
    (255, 0, 255), (255, 0, 120), (0, 140, 255), (0, 255, 255),
    (0, 255, 0), (255, 255, 0), (255, 80, 0), (255, 0, 200),
]
LOVE_COLORS = [(180, 105, 255), (203, 120, 255), (147, 20, 255), (255, 150, 255)]

FINGER_TIPS = [4, 8, 12, 16, 20]
HAND_CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)

# bentuk hati (dinormalisasi), dipakai untuk menggambar partikel hati
_t = np.linspace(0, 2 * math.pi, 32)
HEART_UNIT = np.stack([
    16 * np.sin(_t) ** 3,
    -(13 * np.cos(_t) - 5 * np.cos(2 * _t) - 2 * np.cos(3 * _t) - np.cos(4 * _t)),
], axis=1) / 17.0


# ----------------------------------------------------------------------------
# THREAD KAMERA (async)
# ----------------------------------------------------------------------------
class CameraWorker(threading.Thread):
    def __init__(self, index=0):
        super().__init__(daemon=True)
        self.index = index
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        self.need_reopen = True

    def _open(self):
        if self.cap is not None:
            self.cap.release()
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened() and self.index != 0:
            self.index = 0
            cap = cv2.VideoCapture(0, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap
        self.need_reopen = False

    def run(self):
        while self.running:
            if self.need_reopen:
                self._open()
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)
        if self.cap is not None:
            self.cap.release()

    def read(self):
        with self.lock:
            return self.frame

    def next_camera(self):
        self.index = (self.index + 1) % MAX_CAMERAS
        self.need_reopen = True

    def stop(self):
        self.running = False


# ----------------------------------------------------------------------------
# THREAD MEDIAPIPE (async)
# ----------------------------------------------------------------------------
class HandWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.hands = mp.solutions.hands.Hands(
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.inp = None
        self.result = []
        self.running = True

    def submit(self, frame_bgr):
        with self.lock:
            self.inp = frame_bgr
        self.event.set()

    def run(self):
        while self.running:
            if not self.event.wait(0.1):
                continue
            self.event.clear()
            with self.lock:
                f = self.inp
            if f is None:
                continue
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = self.hands.process(rgb)
            out = []
            if res.multi_hand_landmarks:
                for hl in res.multi_hand_landmarks:
                    out.append([(lm.x, lm.y) for lm in hl.landmark])
            with self.lock:
                self.result = out

    def get(self):
        with self.lock:
            return self.result

    def stop(self):
        self.running = False
        self.event.set()


# ----------------------------------------------------------------------------
# DETEKSI GESTUR
# ----------------------------------------------------------------------------
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def fingers_up(p):
    """Return [jempol, telunjuk, tengah, manis, kelingking] -> True kalau lurus."""
    thumb = dist(p[4], p[17]) > dist(p[3], p[17])
    others = [p[tip][1] < p[tip - 2][1] for tip in (8, 12, 16, 20)]
    return [thumb] + others


def detect_gesture(hands_norm, w, h):
    """Return (nama_filter, pusat_gestur | None)."""
    pts = [[(x * w, y * h) for x, y in hand] for hand in hands_norm]
    if not pts:
        return None, None

    if len(pts) == 2:
        a, b = pts
        size = (dist(a[0], a[9]) + dist(b[0], b[9])) / 2 + 1e-6
        d_thumb = dist(a[4], b[4])
        d_index = dist(a[8], b[8])
        if d_thumb < size * 1.1 and d_index < size * 1.1:
            cx = (a[4][0] + b[4][0] + a[8][0] + b[8][0]) / 4
            cy = (a[4][1] + b[4][1] + a[8][1] + b[8][1]) / 4
            return "LOVE", (int(cx), int(cy))
        if sum(fingers_up(a)) >= 4 and sum(fingers_up(b)) >= 4:
            return "RAIN", None

    for p in pts:
        f = fingers_up(p)
        if f[1] and f[4] and not f[2] and not f[3]:
            return "DISCO", None
    return None, None


# ----------------------------------------------------------------------------
# STATE EFEK
# ----------------------------------------------------------------------------
class FX:
    def __init__(self):
        self.tick = 0
        self.drops = []
        self.splashes = []
        self.bolt = None
        self.hearts = []
        self.sparkles = []
        self.rings = []
        self.trails = {}

    def reset_effects(self):
        self.drops.clear()
        self.splashes.clear()
        self.bolt = None
        self.hearts.clear()
        self.sparkles.clear()
        self.rings.clear()


def glow_add(frame, fx_layer, strength=1.0):
    h, w = fx_layer.shape[:2]
    small = cv2.resize(fx_layer, (w // 4, h // 4))
    blur = cv2.GaussianBlur(small, (0, 0), 4)
    blur = cv2.resize(blur, (w, h))
    out = cv2.add(frame, fx_layer)
    return cv2.addWeighted(out, 1.0, blur, strength, 0)


def tint(frame, bgr, alpha):
    overlay = np.full_like(frame, bgr)
    return cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0)


def heart_pts(cx, cy, size):
    return (HEART_UNIT * size + (cx, cy)).astype(np.int32)


# ----------------------------------------------------------------------------
# EFEK: HUJAN PETIR
# ----------------------------------------------------------------------------
def apply_rain_effect(frame, fx):
    h, w = frame.shape[:2]
    frame = tint(frame, (130, 80, 30), 0.38)

    if len(fx.drops) < 260:
        for _ in range(10):
            fx.drops.append([random.randint(-50, w), random.randint(-h // 2, 0),
                             random.uniform(18, 34), random.randint(14, 30)])

    alive = []
    for d in fx.drops:
        d[1] += d[2]
        d[0] += d[2] * 0.12
        x, y, _, ln = d
        cv2.line(frame, (int(x), int(y)), (int(x - ln * 0.12), int(y - ln)), (235, 225, 255), 1)
        if y > h - random.randint(0, 60):
            if random.random() < 0.3 and len(fx.splashes) < 60:
                fx.splashes.append([x, h - random.randint(5, 40), 0, 8])
        else:
            alive.append(d)
    fx.drops = alive

    splash_alive = []
    for s in fx.splashes:
        s[2] += 1
        r = 3 + s[2] * 2
        cv2.ellipse(frame, (int(s[0]), int(s[1])), (r, max(1, r // 3)), 0, 0, 360, (255, 230, 200), 1)
        if s[2] < s[3]:
            splash_alive.append(s)
    fx.splashes = splash_alive

    # petir
    if fx.bolt is None and random.random() < 0.05:
        x = random.randint(w // 6, w * 5 // 6)
        pts = [(x, 0)]
        steps = 8
        for i in range(1, steps + 1):
            x += random.randint(-45, 45)
            pts.append((x, int(h * i / steps)))
        fx.bolt = [pts, 5]
    if fx.bolt is not None:
        pts, life = fx.bolt
        frame = cv2.addWeighted(frame, 0.8, np.full_like(frame, 255), 0.2, 0)
        arr = np.array(pts, np.int32)
        cv2.polylines(frame, [arr], False, (255, 200, 140), 7)
        cv2.polylines(frame, [arr], False, (255, 255, 255), 2)
        fx.bolt[1] -= 1
        if fx.bolt[1] <= 0:
            fx.bolt = None
    return frame


# ----------------------------------------------------------------------------
# EFEK: HATI TERBANG
# ----------------------------------------------------------------------------
def apply_love_effect(frame, fx, center):
    h, w = frame.shape[:2]
    frame = tint(frame, (190, 90, 255), 0.30)
    fx_layer = np.zeros_like(frame)
    cx, cy = center if center else (w // 2, h // 2)

    # spawn hati & sparkle
    if len(fx.hearts) < 150:
        for _ in range(3):
            fx.hearts.append([cx + random.randint(-50, 50), cy + random.randint(-20, 20),
                              random.uniform(-1.5, 1.5), random.uniform(-6, -2.5),
                              random.randint(8, 24), random.uniform(0, 6.28),
                              random.choice(LOVE_COLORS), random.randint(60, 120)])
    if len(fx.sparkles) < 120:
        fx.sparkles.append([cx + random.randint(-70, 70), cy + random.randint(-40, 40),
                            random.uniform(-2, 2), random.uniform(-4, -1), random.randint(20, 40)])
    if fx.tick % 12 == 0:
        fx.rings.append([cx, cy, 20, 25])

    hearts_alive = []
    for ht in fx.hearts:
        ht[0] += ht[2] + math.sin(ht[5]) * 0.8
        ht[1] += ht[3]
        ht[5] += 0.1
        ht[7] -= 1
        if ht[7] > 0 and ht[1] > -40:
            cv2.fillPoly(fx_layer, [heart_pts(ht[0], ht[1], ht[4])], ht[6])
            hearts_alive.append(ht)
    fx.hearts = hearts_alive

    sp_alive = []
    for s in fx.sparkles:
        s[0] += s[2]
        s[1] += s[3]
        s[4] -= 1
        if s[4] > 0:
            cv2.circle(fx_layer, (int(s[0]), int(s[1])), random.randint(1, 3), (255, 255, 255), -1)
            sp_alive.append(s)
    fx.sparkles = sp_alive

    ring_alive = []
    for r in fx.rings:
        r[2] += 5
        r[3] -= 1
        if r[3] > 0:
            cv2.polylines(fx_layer, [heart_pts(r[0], r[1], r[2])], True, (255, 160, 255), 2)
            ring_alive.append(r)
    fx.rings = ring_alive

    return glow_add(frame, fx_layer, 1.0)


# ----------------------------------------------------------------------------
# EFEK: DISCO / CYBERPUNK LASER
# ----------------------------------------------------------------------------
def apply_disco_effect(frame, t):
    h, w = frame.shape[:2]
    col = DISCO_COLORS[int(t * 12) % len(DISCO_COLORS)]
    frame = tint(frame, col, 0.22)
    fx_layer = np.zeros_like(frame)

    ball = (w // 2, 38)
    n = 9
    for i in range(n):
        ang = math.sin(t * 1.6 + i * 0.7) * 0.8 + (i - n / 2) * 0.22
        end = (int(ball[0] + math.tan(ang) * h * 1.3), h)
        c = DISCO_COLORS[(i + int(t * 6)) % len(DISCO_COLORS)]
        cv2.line(fx_layer, ball, end, c, 2)
    for side_x in (0, w):
        for i in range(4):
            ang = math.sin(t * 1.2 + i + side_x) * 0.6
            end = (int(w / 2 + math.sin(ang * 3 + i) * w * 0.5), int(h * 0.9))
            c = DISCO_COLORS[(i * 2 + int(t * 8)) % len(DISCO_COLORS)]
            cv2.line(fx_layer, (side_x, 0), end, c, 1)

    # bola disko
    cv2.circle(fx_layer, ball, 22, (200, 200, 200), -1)
    for k in range(-2, 3):
        cv2.line(fx_layer, (ball[0] - 22, ball[1] + k * 8), (ball[0] + 22, ball[1] + k * 8), (90, 90, 90), 1)
        cv2.line(fx_layer, (ball[0] + k * 8, ball[1] - 22), (ball[0] + k * 8, ball[1] + 22), (90, 90, 90), 1)
    for i in range(6):
        a = t * 3 + i * 1.05
        cv2.circle(fx_layer, (int(ball[0] + math.cos(a) * 34), int(ball[1] + math.sin(a) * 20)), 2, (255, 255, 255), -1)

    # equalizer
    bars = 28
    bw = w // bars
    for i in range(bars):
        bh = int((0.08 + 0.22 * abs(math.sin(t * 6 + i * 0.55) * math.cos(t * 3.1 + i * 0.3))) * h)
        c = DISCO_COLORS[(i + int(t * 5)) % len(DISCO_COLORS)]
        cv2.rectangle(fx_layer, (i * bw + 2, h - 34 - bh), ((i + 1) * bw - 2, h - 34), c, -1)

    return glow_add(frame, fx_layer, 0.9)


# ----------------------------------------------------------------------------
# GAMBAR SKELETON & JEJAK JARI
# ----------------------------------------------------------------------------
def draw_hand_skeleton(frame, hand_px, color):
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, hand_px[a], hand_px[b], color, 2, cv2.LINE_AA)
    for i, p in enumerate(hand_px):
        r = 5 if i in FINGER_TIPS else 3
        cv2.circle(frame, p, r, (255, 255, 255), -1, cv2.LINE_AA)


def update_trails(frame, fx, hands_px, color):
    if not hands_px:
        fx.trails.clear()
        return
    for hi, hand in enumerate(hands_px):
        for tip in FINGER_TIPS:
            dq = fx.trails.setdefault((hi, tip), deque(maxlen=12))
            dq.append(hand[tip])
    for dq in fx.trails.values():
        pts = list(dq)
        for i in range(1, len(pts)):
            th = max(1, int(5 * i / len(pts)))
            cv2.line(frame, pts[i - 1], pts[i], color, th, cv2.LINE_AA)


def put_text_shadow(img, text, org, scale, color, thick=1):
    cv2.putText(img, text, (org[0] + 1, org[1] + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    cam = CameraWorker(0)
    hand_worker = HandWorker()
    cam.start()
    hand_worker.start()

    fx = FX()
    is_mirrored = True
    is_fullscreen = False
    prev_filter = None
    prev_frame_time = time.time()
    fps_display = 0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, RENDER_W, RENDER_H)

    while True:
        raw = cam.read()
        if raw is None:
            cv2.waitKey(10)
            continue

        frame = cv2.resize(raw, (RENDER_W, RENDER_H))
        if is_mirrored:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # kirim ke thread mediapipe (resolusi kecil biar cepat)
        hand_worker.submit(cv2.resize(frame, (480, 270)))
        hands_norm = hand_worker.get()
        hands_px = [[(int(x * w), int(y * h)) for x, y in hd] for hd in hands_norm]

        active_filter, center = detect_gesture(hands_norm, w, h)
        if active_filter != prev_filter:
            fx.reset_effects()
            prev_filter = active_filter
        fx.tick += 1
        now = time.time()

        # warna skeleton sesuai filter
        skel_col = (0, 255, 170)
        if active_filter == "DISCO":
            skel_col = DISCO_COLORS[int(now * 12) % len(DISCO_COLORS)]
        elif active_filter == "LOVE":
            skel_col = (210, 110, 255)
        elif active_filter == "RAIN":
            skel_col = (255, 210, 120)

        # render filter sesuai gestur
        if active_filter == "RAIN":
            frame = apply_rain_effect(frame, fx)
            put_text_shadow(frame, "FILTER: EXTREME THUNDERSTORM", (16, 34), 0.8, (255, 230, 200), 2)
        elif active_filter == "LOVE":
            frame = apply_love_effect(frame, fx, center)
            put_text_shadow(frame, "FILTER: FLYING LOVE STREAM", (16, 34), 0.8, (255, 180, 255), 2)
        elif active_filter == "DISCO":
            frame = apply_disco_effect(frame, now)
            put_text_shadow(frame, "FILTER: CYBERPUNK LASER CLUB", (16, 34), 0.8, (255, 255, 0), 2)
        else:
            fx.reset_effects()

        update_trails(frame, fx, hands_px, skel_col)
        for hp in hands_px:
            draw_hand_skeleton(frame, hp, skel_col)

        # hitung FPS (smoothing)
        t_now = time.time()
        inst_fps = 1.0 / max(t_now - prev_frame_time, 1e-5)
        prev_frame_time = t_now
        fps_display = int(fps_display * 0.88 + inst_fps * 0.12)

        # panel info bawah
        mirror_status = "ON" if is_mirrored else "OFF"
        info = f"FPS: {fps_display} (Async) | [M] Mirror: {mirror_status} | [F] Fullscreen | [C] Kamera | [Q] Keluar"
        bar = frame.copy()
        cv2.rectangle(bar, (0, h - 34), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(bar, 0.6, frame, 0.4, 0)
        cv2.putText(frame, info, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("m"):
            is_mirrored = not is_mirrored
        elif key == ord("f"):
            is_fullscreen = not is_fullscreen
            mode = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)
        elif key == ord("c"):
            cam.next_camera()

        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    cam.stop()
    hand_worker.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
