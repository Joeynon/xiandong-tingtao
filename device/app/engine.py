"""
仙洞聽濤 互動引擎（只用 numpy + OpenCV，不含視窗與硬體，方便單獨測試）

狀態：IDLE(①黑白詩境) → ACTIVE(②③④⑤⑥) → UNLOCK(⑦詩境解鎖) → FADING(⑧回歸黑白) → IDLE
"""
import os, math, time
from dataclasses import dataclass, field
import numpy as np
import cv2

REGIONS = ["sky", "grass", "cave", "sea"]


@dataclass
class Inputs:
    present_mm: float = 9999.0          # ToF 距離（mm），沒接感測器時由鍵盤模擬
    hand: tuple | None = None           # 手在畫面上的位置 (x, y)，0~1；沒偵測到手 = None
    hand_speed: float = 0.0             # 手的移動速度（畫面寬/秒）
    touches: int = 0                    # MPR121 觸控位元（bit i = 電極 i）
    encoder: float = 0.33               # 0~1：清晨→白晝→夜晚→清晨


@dataclass
class Output:
    frame: np.ndarray = None            # BGR uint8
    hint: str = ""
    poem_alpha: list = field(default_factory=lambda: [0, 0, 0, 0])
    sounds: list = field(default_factory=list)       # 這一幀要觸發的一次性音效
    loops: dict = field(default_factory=dict)        # 持續音效的音量 0~1
    state: str = "IDLE"
    progress: dict = field(default_factory=dict)


class Engine:
    def __init__(self, cfg, asset_dir):
        self.cfg = cfg
        W, H = cfg["engine_size"]
        self.W, self.H = W, H
        rd = lambda n, flag=cv2.IMREAD_COLOR: cv2.imread(os.path.join(asset_dir, n), flag)
        self.bw = cv2.resize(rd("bw.png"), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        self.color = cv2.resize(rd("color.png"), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        self.mask = {}
        for r in REGIONS:
            m = cv2.resize(rd(f"mask_{r}.png", cv2.IMREAD_GRAYSCALE), (W, H))
            self.mask[r] = cv2.GaussianBlur(m, (0, 0), 6).astype(np.float32) / 255.0
        self.mask_bin = {r: self.mask[r] > 0.5 for r in REGIONS}
        self.area = {r: max(1.0, float(self.mask_bin[r].sum())) for r in REGIONS}
        # 海面閃爍用的座標
        ys, xs = np.nonzero(self.mask_bin["sea"])
        self.sea_box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if len(ys) else (0, 1, 0, 1)
        y0, y1, x0, x1 = self.sea_box
        self.sea_yy, self.sea_xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        self._blob_cache = {}
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.state = "IDLE"
        self.paint = {r: np.zeros((self.H, self.W), np.float32) for r in REGIONS}
        self.cover = {r: 0.0 for r in REGIONS}
        self.done = {r: False for r in REGIONS}
        self.buddha_found = [False] * len(self.cfg["buddhas"])
        self.unlock = 0.0          # 全彩程度
        self.unlock_t = 0.0
        self.present_since = None
        self.absent_since = None
        self.wake = 0.0            # 從黑白到「被喚醒」的亮度
        self.sea_energy = 0.0
        self.touch_t = [0.0] * 12
        self.t = 0.0
        self.frame_i = 0

    # ------------------------------------------------------------------
    def _blob(self, r):
        r = int(max(4, r))
        if r not in self._blob_cache:
            k = 2 * r + 1
            g = cv2.getGaussianKernel(k, r / 2.2)
            b = (g @ g.T).astype(np.float32)
            self._blob_cache[r] = b / b.max()
        return self._blob_cache[r]

    def _stamp(self, region, x, y, radius, strength):
        """在 region 的上色遮罩上蓋一個柔邊圓點（x, y 為 0~1）"""
        b = self._blob(radius)
        r = b.shape[0] // 2
        cx, cy = int(x * self.W), int(y * self.H)
        x0, x1 = max(0, cx - r), min(self.W, cx + r + 1)
        y0, y1 = max(0, cy - r), min(self.H, cy + r + 1)
        if x0 >= x1 or y0 >= y1:
            return
        sub = b[y0 - (cy - r):y1 - (cy - r), x0 - (cx - r):x1 - (cx - r)]
        p = self.paint[region][y0:y1, x0:x1]
        np.minimum(p + sub * strength, 1.5, out=p)

    def _region_at(self, x, y):
        bx = self.cfg["buddhas"]; rad = self.cfg["thresholds"]["buddha_radius"]
        for (u, v) in bx:
            if math.hypot(x - u, (y - v) * self.H / self.W) < rad * 1.6:
                return "cave"
        px, py = min(self.W - 1, max(0, int(x * self.W))), min(self.H - 1, max(0, int(y * self.H)))
        best, val = None, 0.3
        for r in ["sea", "sky", "cave", "grass"]:
            if self.mask[r][py, px] > val:
                best, val = r, self.mask[r][py, px]
        return best

    # ------------------------------------------------------------------
    def update(self, dt, inp: Inputs) -> Output:
        cfg, th = self.cfg, self.cfg["thresholds"]
        self.t += dt
        self.frame_i += 1
        out = Output()
        present = inp.present_mm < cfg["presence"]["enter_mm"]

        # ---------- ① / ⑧ 有人、沒人 ----------
        if present:
            self.absent_since = None
            if self.present_since is None:
                self.present_since = self.t
        else:
            self.present_since = None
            if self.absent_since is None:
                self.absent_since = self.t

        if self.state == "IDLE":
            if self.present_since is not None and self.t - self.present_since >= cfg["presence"]["enter_hold_s"]:
                self.state = "ACTIVE"
        elif self.state in ("ACTIVE", "UNLOCK"):
            if self.absent_since is not None and self.t - self.absent_since >= cfg["presence"]["leave_timeout_s"]:
                self.state = "FADING"
        elif self.state == "FADING":
            if present:
                self.state = "ACTIVE"
            else:
                k = math.exp(-dt * 1.2)
                for r in REGIONS:
                    self.paint[r] *= k
                self.unlock *= k
                if max(self.unlock, *(float(self.paint[r].max()) for r in REGIONS)) < 0.02:
                    self.reset()

        target_wake = 1.0 if self.state != "IDLE" else 0.0
        self.wake += (target_wake - self.wake) * min(1, dt * 1.5)

        hand_region = None
        spot = None
        wind = rustle = 0.0
        if self.state in ("ACTIVE", "UNLOCK"):
            # ---------- ②④⑤ 手勢 ----------
            if inp.hand is not None:
                hx, hy = inp.hand
                hand_region = self._region_at(hx, hy)
                if hand_region == "sky" and inp.hand_speed > th["sky_min_speed"]:
                    s = min(1.0, inp.hand_speed / 2.0)
                    self._stamp("sky", hx, hy, 70 + 40 * s, 0.10 + 0.15 * s)
                    # 霞光往外暈開：在附近再補幾點
                    for _ in range(2):
                        self._stamp("sky", hx + np.random.uniform(-.08, .08), hy + np.random.uniform(-.06, .06), 50, 0.06)
                    wind = min(1.0, 0.3 + s)
                if hand_region == "cave":
                    spot = (hx, hy)
                    self._stamp("cave", hx, hy, 55, 0.05)
                    for i, (u, v) in enumerate(cfg["buddhas"]):
                        if not self.buddha_found[i] and math.hypot(hx - u, (hy - v) * self.H / self.W) < th["buddha_radius"]:
                            self.buddha_found[i] = True
                            self._stamp("cave", u, v, 110, 1.0)
                            out.sounds.append("bell")
                if hand_region == "sea":
                    self.sea_energy += (min(1.0, inp.hand_speed / 1.5) - self.sea_energy) * min(1, dt * 3)
                else:
                    self.sea_energy *= math.exp(-dt * 0.8)
            else:
                self.sea_energy *= math.exp(-dt * 0.8)
            if self.sea_energy > 0.15:
                ys, xs = self.sea_box[0:2], self.sea_box[2:4]
                for _ in range(1 + int(self.sea_energy * 3)):
                    x = np.random.uniform(xs[0], xs[1]) / self.W
                    y = np.random.uniform(ys[0], ys[1]) / self.H
                    self._stamp("sea", x, y, 45 + 50 * self.sea_energy, 0.08 * self.sea_energy)

            # ---------- ③ 觸木生春 ----------
            seeds = cfg["electrode_seeds"]
            for i in range(len(seeds)):
                if inp.touches >> i & 1:
                    self.touch_t[i] += dt
                    if self.touch_t[i] >= th["touch_hold_s"]:
                        g = min(1.0, (self.touch_t[i] - th["touch_hold_s"]) / 3.0)
                        u, v = seeds[i]
                        self._stamp("grass", u, v, 40 + 140 * g, 0.07)
                        rustle = 1.0
                else:
                    self.touch_t[i] = 0.0

            # ---------- 完成度（每 6 幀算一次） ----------
            if self.frame_i % 6 == 0:
                for r in REGIONS:
                    self.cover[r] = float(np.minimum(self.paint[r], 1.0)[self.mask_bin[r]].sum() / self.area[r])
                self.done["sky"] = self.cover["sky"] >= th["sky_done"]
                self.done["grass"] = self.cover["grass"] >= th["grass_done"]
                self.done["sea"] = self.cover["sea"] >= th["sea_done"]
                self.done["cave"] = all(self.buddha_found) and self.cover["cave"] >= th["cave_cover_done"]

            # ---------- ⑦ 詩境解鎖 ----------
            if self.state == "ACTIVE" and all(self.done.values()):
                self.state = "UNLOCK"
                self.unlock_t = 0.0
                out.sounds.append("chime")
                out.sounds.append("recite")
            if self.state == "UNLOCK":
                self.unlock_t += dt
                self.unlock = min(1.0, self.unlock + dt / 3.0)

        # ---------- 畫面 ----------
        out.frame = self._render(spot, inp.encoder)
        out.state = self.state
        out.progress = {**{r: round(self.cover[r], 2) for r in REGIONS},
                        "buddha": sum(self.buddha_found), "sea_energy": round(self.sea_energy, 2)}
        h = cfg["hints"]
        if self.state == "IDLE":
            out.hint = h["idle"]
        elif self.state == "UNLOCK":
            out.hint = h["done"] if self.unlock_t > 12 else ""
        elif self.state == "ACTIVE":
            for r in ["sky", "grass", "cave", "sea"]:
                if not self.done[r]:
                    out.hint = h[r]; break
        if self.state == "UNLOCK":
            out.poem_alpha = [float(np.clip((self.unlock_t - 2.0 - i * 2.5) / 1.0, 0, 1)) for i in range(4)]
        out.loops = {"waves": (0.15 + 0.35 * self.wake + 0.5 * self.sea_energy) if self.state != "IDLE" else 0.12,
                     "wind": wind, "rustle": rustle}
        return out

    # ------------------------------------------------------------------
    def _render(self, spot, enc):
        alpha = np.zeros((self.H, self.W), np.float32)
        for r in REGIONS:
            np.maximum(alpha, np.minimum(self.paint[r], 1.0) * self.mask[r], out=alpha)
        if self.unlock > 0:
            np.maximum(alpha, self.unlock, out=alpha)
        img = self.bw + (self.color - self.bw) * alpha[..., None]

        # 洞穴尚未探索完：洞內偏暗，手掌像燈一樣照亮
        if self.state in ("ACTIVE",) and not self.done["cave"]:
            light = np.full((self.H, self.W), 0.55, np.float32)
            if spot is not None:
                b = self._blob(120); r = b.shape[0] // 2
                cx, cy = int(spot[0] * self.W), int(spot[1] * self.H)
                x0, x1 = max(0, cx - r), min(self.W, cx + r + 1)
                y0, y1 = max(0, cy - r), min(self.H, cy + r + 1)
                if x0 < x1 and y0 < y1:
                    sub = b[y0 - (cy - r):y1 - (cy - r), x0 - (cx - r):x1 - (cx - r)]
                    light[y0:y1, x0:x1] = np.maximum(light[y0:y1, x0:x1], 0.55 + 0.75 * sub)
            dim = 1 - self.mask["cave"] * (1 - light)
            img *= dim[..., None]

        # 海面波光：浪越大閃得越明顯
        if self.sea_energy > 0.02:
            y0, y1, x0, x1 = self.sea_box
            wave = np.sin(self.sea_yy * 0.09 + self.sea_xx * 0.025 + self.t * (2 + 4 * self.sea_energy))
            gain = 1 + 0.22 * self.sea_energy * wave * self.mask["sea"][y0:y1, x0:x1]
            img[y0:y1, x0:x1] *= gain[..., None]

        # ⑥ 曉夜流轉：0 清晨暖橘 → 0.33 白晝 → 0.66 夜晚靛藍 → 1 回清晨
        keys = [(0.0, (0.80, 0.90, 1.08)), (0.33, (1.0, 1.0, 1.0)), (0.66, (1.06, 0.76, 0.66)), (1.0, (0.80, 0.90, 1.08))]
        e = enc % 1.0
        for (a, ca), (b, cb) in zip(keys, keys[1:]):
            if a <= e <= b:
                k = (e - a) / (b - a)
                tint = np.array([ca[i] + (cb[i] - ca[i]) * k for i in range(3)], np.float32)  # BGR
                break
        tint = 1 + (tint - 1) * self.wake          # 黑白詩境時不染色
        bright = 0.80 + 0.20 * self.wake
        img *= tint * bright
        return np.clip(img, 0, 255).astype(np.uint8)
