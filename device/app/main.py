"""
仙洞聽濤 互動投影 主程式

    python main.py            # 全螢幕
    python main.py --window   # 視窗模式（開發用）

沒接 Arduino / 攝影機也能跑，用鍵盤滑鼠模擬：
    P        有人站上／離開（模擬 ToF）
    1 ~ 6    按住 = 觸摸草木第 1~6 片（模擬 MPR121）
    ← → / 滾輪  轉動旋鈕（模擬 EC11）
    M        切換：滑鼠當作手（模擬攝影機手勢）
    D        顯示／隱藏除錯資訊
    R        重置        ESC  離開
"""
import os, sys, json, time, math, threading, argparse
import numpy as np
import cv2
import pygame

from engine import Engine, Inputs

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")


# ======================================================================
# Arduino 序列埠：讀 "D:812,T:5,E:-3"
# ======================================================================
class SerialReader(threading.Thread):
    def __init__(self, cfg):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.dist = 9999.0
        self.touch = 0
        self.enc = 0
        self.ok = False
        self.status = "未連線"
        self.last = 0.0

    def _find_port(self):
        from serial.tools import list_ports
        want = self.cfg["port"]
        if want != "auto":
            return want
        for p in list_ports.comports():
            d = f"{p.description} {p.manufacturer} {p.hwid}".lower()
            if any(k in d for k in ("arduino", "ch340", "ch910", "usb serial", "wch", "cp210", "2341:")):
                return p.device
        return None

    def run(self):
        try:
            import serial
        except ImportError:
            self.status = "未安裝 pyserial"
            return
        while True:
            port = self._find_port()
            if not port:
                self.status = "找不到 Arduino"; self.ok = False
                time.sleep(2); continue
            try:
                with serial.Serial(port, self.cfg["baud"], timeout=1) as s:
                    self.status = f"已連線 {port}"
                    while True:
                        line = s.readline().decode(errors="ignore").strip()
                        if not line:
                            continue
                        try:
                            kv = dict(p.split(":") for p in line.split(","))
                            self.dist = float(kv.get("D", self.dist))
                            self.touch = int(kv.get("T", self.touch))
                            self.enc = int(kv.get("E", self.enc))
                            self.ok = True
                            self.last = time.time()
                        except ValueError:
                            pass
            except Exception as e:
                self.status = f"斷線：{e}"; self.ok = False
                time.sleep(2)


# ======================================================================
# 攝影機手勢：MediaPipe Hands 取掌心（landmark 9）
# ======================================================================
class HandTracker(threading.Thread):
    def __init__(self, cfg):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.hand = None
        self.speed = 0.0
        self.t_hand = 0.0
        self.status = "啟動中"
        self.preview = None

    def run(self):
        try:
            import mediapipe as mp
            hands = mp.solutions.hands.Hands(max_num_hands=1, model_complexity=0,
                                             min_detection_confidence=0.6, min_tracking_confidence=0.5)
        except Exception as e:
            self.status = f"MediaPipe 無法使用（{e}），請安裝 mediapipe==0.10.14"
            return
        cap = cv2.VideoCapture(self.cfg["index"])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            self.status = "打不開攝影機"
            return
        self.status = "攝影機運作中"
        mx, my = self.cfg["map_x"], self.cfg["map_y"]
        prev, prev_t = None, None
        while True:
            ok, f = cap.read()
            if not ok:
                time.sleep(0.05); continue
            if self.cfg["mirror"]:
                f = cv2.flip(f, 1)
            res = hands.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            now = time.time()
            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0].landmark[9]
                x = (lm.x - mx[0]) / (mx[1] - mx[0])
                y = (lm.y - my[0]) / (my[1] - my[0])
                x, y = min(1, max(0, x)), min(1, max(0, y))
                if prev is not None and now > prev_t:
                    v = math.hypot(x - prev[0], y - prev[1]) / (now - prev_t)
                    self.speed += (v - self.speed) * 0.35
                prev, prev_t = (x, y), now
                self.hand, self.t_hand = (x, y), now
                cv2.circle(f, (int(lm.x * f.shape[1]), int(lm.y * f.shape[0])), 10, (0, 200, 255), -1)
            else:
                self.speed *= 0.8
                prev = None
            self.preview = f

    def get(self):
        if self.hand is not None and time.time() - self.t_hand < 0.3:
            return self.hand, self.speed
        return None, 0.0


# ======================================================================
def find_font(size):
    for name in ("microsoftjhenghei", "microsoftjhengheiui", "msjh", "notosanscjktc", "notosanstc",
                 "notosanscjk", "pingfangtc", "heitimedium", "heititc", "arialunicodems"):
        path = pygame.font.match_font(name)
        if path:
            return pygame.font.Font(path, size)
    print("⚠ 找不到中文字型，中文可能顯示成方塊")
    return pygame.font.Font(None, size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
    eng = Engine(cfg, ASSETS)

    pygame.mixer.pre_init(22050, -16, 2, 512)
    pygame.init()
    win = cfg["window"]
    if win["fullscreen"] and not args.window:
        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    else:
        screen = pygame.display.set_mode((win["width"] // 2, win["height"] // 2), pygame.RESIZABLE)
    pygame.display.set_caption("仙洞聽濤")
    pygame.mouse.set_visible(args.window)
    clock = pygame.time.Clock()
    f_hint, f_poem, f_dbg = find_font(40), find_font(64), find_font(20)

    # ---- 音效 ----
    snd_dir = os.path.join(ASSETS, "sounds")
    def load(n):
        p = os.path.join(snd_dir, n + ".wav")
        return pygame.mixer.Sound(p) if os.path.exists(p) else None
    loops = {n: load(n) for n in ("waves", "wind", "rustle")}
    shots = {n: load(n) for n in ("bell", "chime", "recite")}
    loop_vol = {n: 0.0 for n in loops}
    for s in loops.values():
        if s: s.set_volume(0); s.play(loops=-1)

    ser = SerialReader(cfg["serial"]); ser.start()
    cam = HandTracker(cfg["camera"]); cam.start()

    sim_present = False
    mouse_hand = False
    debug = args.window
    enc_offset = 0.33
    sim_enc = 0
    last_mouse, last_mouse_t, mouse_speed = None, time.time(), 0.0

    running = True
    while running:
        dt = min(0.1, clock.tick(win["fps"]) / 1000.0)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE: running = False
                elif e.key == pygame.K_p: sim_present = not sim_present
                elif e.key == pygame.K_m: mouse_hand = not mouse_hand; pygame.mouse.set_visible(True)
                elif e.key == pygame.K_d: debug = not debug
                elif e.key == pygame.K_r: eng.reset()
                elif e.key == pygame.K_RIGHT: sim_enc += 2
                elif e.key == pygame.K_LEFT: sim_enc -= 2
            elif e.type == pygame.MOUSEWHEEL:
                sim_enc += e.y

        # ---- 組合輸入：硬體優先，鍵盤滑鼠補位 ----
        inp = Inputs()
        hw = ser.ok and time.time() - ser.last < 1.0
        inp.present_mm = ser.dist if hw else 9999.0
        if sim_present:
            inp.present_mm = 800.0
        keys = pygame.key.get_pressed()
        sim_touch = sum(1 << i for i, k in enumerate((pygame.K_1, pygame.K_2, pygame.K_3,
                                                         pygame.K_4, pygame.K_5, pygame.K_6)) if keys[k])
        inp.touches = (ser.touch if hw else 0) | sim_touch
        counts = (ser.enc if hw else 0) + sim_enc
        inp.encoder = (enc_offset + counts / cfg["encoder"]["counts_per_cycle"]) % 1.0

        # 畫面在視窗中的位置（滑鼠座標要換算）
        sw, sh = screen.get_size()
        W, H = eng.W, eng.H
        scale = min(sw / W, sh / H)
        dw, dh = int(W * scale), int(H * scale)
        ox, oy = (sw - dw) // 2, (sh - dh) // 2

        hand, speed = cam.get()
        if mouse_hand:
            mx, my = pygame.mouse.get_pos()
            now = time.time()
            p = ((mx - ox) / dw, (my - oy) / dh)
            if last_mouse is not None and now > last_mouse_t:
                v = math.hypot(p[0] - last_mouse[0], p[1] - last_mouse[1]) / (now - last_mouse_t)
                mouse_speed += (v - mouse_speed) * 0.3
            last_mouse, last_mouse_t = p, now
            if 0 <= p[0] <= 1 and 0 <= p[1] <= 1:
                hand, speed = p, mouse_speed
        inp.hand, inp.hand_speed = hand, speed

        out = eng.update(dt, inp)

        # ---- 音效 ----
        for n in out.sounds:
            if shots.get(n): shots[n].play()
        for n, s in loops.items():
            if s:
                target = out.loops.get(n, 0.0)
                loop_vol[n] += (target - loop_vol[n]) * min(1, dt * 4)
                s.set_volume(loop_vol[n])

        # ---- 畫面 ----
        rgb = cv2.cvtColor(out.frame, cv2.COLOR_BGR2RGB)
        surf = pygame.image.frombuffer(rgb.tobytes(), (W, H), "RGB")
        surf = pygame.transform.smoothscale(surf, (dw, dh))
        screen.fill((10, 16, 28))
        screen.blit(surf, (ox, oy))

        if out.hint:
            t = f_hint.render(out.hint, True, (255, 255, 255))
            pad = 18
            box = pygame.Surface((t.get_width() + pad * 2, t.get_height() + pad), pygame.SRCALPHA)
            pygame.draw.rect(box, (10, 20, 35, 170), box.get_rect(), border_radius=16)
            bx = (sw - box.get_width()) // 2
            by = oy + dh - box.get_height() - 30
            screen.blit(box, (bx, by))
            screen.blit(t, (bx + pad, by + pad // 2))

        if any(out.poem_alpha):
            y = oy + int(dh * 0.08)
            for line, a in zip(cfg["poem"], out.poem_alpha):
                if a <= 0:
                    y += f_poem.get_height() + 12; continue
                shadow = f_poem.render(line, True, (20, 20, 20)); shadow.set_alpha(int(160 * a))
                t = f_poem.render(line, True, (255, 248, 230)); t.set_alpha(int(255 * a))
                x = ox + int(dw * 0.62)
                screen.blit(shadow, (x + 3, y + 3)); screen.blit(t, (x, y))
                y += f_poem.get_height() + 12

        if debug:
            lines = [f"狀態 {out.state}   FPS {clock.get_fps():.0f}",
                     f"Arduino：{ser.status}   距離 {inp.present_mm:.0f} mm   觸控 {inp.touches:06b}   旋鈕 {inp.encoder:.2f}",
                     f"攝影機：{cam.status}   手 {None if hand is None else tuple(round(v, 2) for v in hand)}   速度 {speed:.2f}",
                     f"完成度 {out.progress}",
                     f"模擬：P 有人={sim_present}  M 滑鼠當手={mouse_hand}  1~6 草木  ←→ 旋鈕  R 重置"]
            for i, s in enumerate(lines):
                screen.blit(f_dbg.render(s, True, (255, 230, 120)), (12, 10 + i * 26))
            if cam.preview is not None:
                pv = cv2.cvtColor(cv2.resize(cam.preview, (240, 180)), cv2.COLOR_BGR2RGB)
                screen.blit(pygame.image.frombuffer(pv.tobytes(), (240, 180), "RGB"), (sw - 252, 12))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
