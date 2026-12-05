"""
產生「暫用」素材：上色版插畫、區域遮罩、音效。
文創組交出正式素材後，直接覆蓋 assets/ 裡同名檔案即可，不用再跑這支。

    python gen_assets.py

需要的正式素材（同一尺寸）：
  assets/bw.png          黑白線稿
  assets/color.png       完整上色版（構圖與線稿完全對齊）
  assets/mask_sky.png    天空區域（白=是，黑=否），以下同
  assets/mask_grass.png  草木區域
  assets/mask_cave.png   洞穴與石階區域
  assets/mask_sea.png    海浪區域
  assets/sounds/*.wav    海浪、風、草葉、鐘聲、解鎖音（可選 recite.wav 吟誦）
"""
import os, wave
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "assets")
S = os.path.join(A, "sounds")
os.makedirs(S, exist_ok=True)

# ---------- 區域多邊形（比例座標，對應暫用線稿） ----------
POLY = {
    "sky":   [[(0.30, 0.0), (1.0, 0.0), (1.0, 0.58), (0.82, 0.52), (0.75, 0.45),
               (0.72, 0.30), (0.55, 0.28), (0.48, 0.18), (0.30, 0.12)]],
    "grass": [[(0.0, 0.0), (0.45, 0.0), (0.40, 0.20), (0.18, 0.30), (0.10, 0.55), (0.0, 0.58)],
              [(0.0, 0.50), (0.20, 0.55), (0.27, 0.62), (0.28, 1.0), (0.0, 1.0)],
              [(0.66, 0.18), (0.86, 0.28), (0.84, 0.50), (0.72, 0.46)]],
    "cave":  [[(0.17, 0.30), (0.60, 0.30), (0.60, 0.66), (0.17, 0.66)],
              [(0.20, 0.62), (0.58, 0.62), (0.60, 1.0), (0.20, 1.0)],
              [(0.50, 0.20), (0.66, 0.20), (0.66, 0.34), (0.50, 0.34)]],
    "sea":   [[(0.76, 0.58), (1.0, 0.58), (1.0, 1.0), (0.72, 1.0), (0.70, 0.85), (0.78, 0.75)]],
}
COLOR = {  # RGB
    "sky":   ((248, 140, 80), (252, 205, 160)),   # 上→下 漸層：霞光
    "grass": ((95, 165, 80), (60, 130, 70)),
    "cave":  ((205, 160, 105), (170, 130, 95)),
    "sea":   ((80, 150, 205), (40, 95, 170)),
}
BASE = (238, 228, 210)


def build_images():
    src = cv2.imread(os.path.join(A, "bw_source.jpg"))
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cv2.imwrite(os.path.join(A, "bw.png"), cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))

    ink = gray.astype(np.float32)[..., None] / 255.0
    color = np.ones((h, w, 3), np.float32) * np.array(BASE[::-1], np.float32)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    for name, polys in POLY.items():
        m = np.zeros((h, w), np.uint8)
        for poly in polys:
            pts = np.array([[x * w, y * h] for x, y in poly], np.int32)
            cv2.fillPoly(m, [pts], 255)
        cv2.imwrite(os.path.join(A, f"mask_{name}.png"), m)
        soft = cv2.GaussianBlur(m, (0, 0), 12).astype(np.float32)[..., None] / 255.0
        c0 = np.array(COLOR[name][0][::-1], np.float32)
        c1 = np.array(COLOR[name][1][::-1], np.float32)
        grad = c0 * (1 - yy) + c1 * yy
        color = color * (1 - soft) + grad * soft
    out = np.clip(color * ink, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(A, "color.png"), out)


# ---------- 暫用音效 ----------
SR = 22050

def save(name, x):
    x = np.clip(x / (np.abs(x).max() + 1e-9) * 0.8, -1, 1)
    with wave.open(os.path.join(S, name), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR)
        f.writeframes((x * 32767).astype(np.int16).tobytes())

def lowpass(x, k):
    return np.convolve(x, np.ones(k) / k, mode="same")

def loopable(x, fade=0.5):
    n = int(fade * SR); x = x.copy()
    x[:n] = x[:n] * np.linspace(0, 1, n) + x[-n:] * np.linspace(1, 0, n)
    return x[:-n]

def build_sounds():
    rng = np.random.default_rng(1)
    t = np.arange(int(SR * 8.5)) / SR
    surf = lowpass(rng.standard_normal(t.size), 18) * (0.35 + 0.65 * np.sin(2 * np.pi * t / 4.25) ** 2)
    save("waves.wav", loopable(surf))
    wind = lowpass(rng.standard_normal(t.size), 60) * (0.6 + 0.4 * np.sin(2 * np.pi * t / 2.8))
    save("wind.wav", loopable(wind))
    rustle = (rng.standard_normal(t.size) - lowpass(rng.standard_normal(t.size), 8)) * \
             (rng.random(t.size) < 0.02).astype(float).cumsum() % 2
    chirp = np.sin(2 * np.pi * 4200 * t) * (np.sin(2 * np.pi * 9 * t) > 0.6) * (np.sin(2 * np.pi * 0.7 * t) > 0)
    save("rustle.wav", loopable(lowpass(rustle, 3) * 0.6 + chirp * 0.15))
    tb = np.arange(int(SR * 5)) / SR
    bell = sum(a * np.sin(2 * np.pi * f * tb) * np.exp(-tb * d)
               for f, a, d in [(220, 1, 0.6), (440, .5, .9), (587, .35, 1.2), (880, .25, 1.6), (1170, .2, 2.2)])
    save("bell.wav", bell)
    tc = np.arange(int(SR * 4)) / SR
    chime = sum(np.sin(2 * np.pi * f * tc) * np.exp(-(tc - i * 0.25).clip(0) * 1.5) * (tc > i * 0.25)
                for i, f in enumerate([523, 659, 784, 1047]))
    save("chime.wav", chime)


if __name__ == "__main__":
    build_images()
    build_sounds()
    print("暫用素材已產生在", A)
