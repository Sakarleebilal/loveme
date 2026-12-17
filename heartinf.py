#!/usr/bin/env python3
"""heartinf.py - ASCII kalp + sonsuzluk animasyonu -> 1080x1920 dikey video (Reels).

Kurulum : pip install numpy opencv-python pillow   (ve ffmpeg)
Kullanim: python3 heartinf.py --out heartinf.mp4      (istege bagli: --handle @hesap)
Onizleme: python3 heartinf.py --preview 2 6 12 22     (sadece PNG kareleri uretir)
Altta kayan kod, bu dosyanin kendisidir.
"""
import argparse, glob, math, os, re, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, DUR = 1080, 1920, 28.0
ROWS, COLS, CW, CH = 44, 90, 8, 16             # karakter izgarasi, hucre boyutu (px)
SCALE, ART_Y = 1.5, 70                         # sanat paneli 720px -> 1080px
ART_H = int(ROWS * CH * SCALE)
PH, CODE_Y, LH, FS = 580, 1340, 40, 27         # kod paneli
SCARLET = np.array([1.0, 0.13, 0.15], np.float32)
WHITE = np.array([1.0, 1.0, 1.0], np.float32)
RAMP = " .:-=+*/xo?%&8H#@"                     # yogunluga gore karakterler
T0, DRAW, T_FILL, T_BEAT, T_FIN, T_END = 0.6, 3.2, 4.2, 8.2, 20.0, 25.2
BPM, K, HY, A, IY, THICK = 72, 15.0, -30.0, 330.0, -40.0, 13.0


def find_font(names):
    roots = ["/usr/share/fonts/**/", "/System/Library/Fonts/**/", "C:/Windows/Fonts/",
             os.path.expanduser("~/.fonts/"), os.path.expanduser("~/Library/Fonts/")]
    for n in names:
        for r in roots:
            hit = glob.glob(r + n, recursive=True)
            if hit:
                return hit[0]
    sys.exit("Monospace font bulunamadi (DejaVu Sans Mono kur).")


FONT_R = find_font(["DejaVuSansMono.ttf", "consola.ttf", "Menlo.ttc", "LiberationMono-Regular.ttf"])
FONT_B = find_font(["DejaVuSansMono-Bold.ttf", "consolab.ttf", "Menlo.ttc", "LiberationMono-Bold.ttf"])


def make_atlas():
    font = ImageFont.truetype(FONT_B, 14)
    atlas = np.zeros((len(RAMP), CH, CW), np.uint8)
    for i, ch in enumerate(RAMP):
        if ch == " ":
            continue
        im = Image.new("L", (CW, CH), 0)
        ImageDraw.Draw(im).text((CW / 2, CH - 4), ch, font=font, fill=255, anchor="ms")
        atlas[i] = np.asarray(im)
    return atlas


# ==== ART ====
ATLAS = make_atlas()
R, C = np.mgrid[0:ROWS, 0:COLS]
X = ((C + 0.5) * CW - COLS * CW / 2).astype(np.float32)
Y = ((R + 0.5) * CH - ROWS * CH / 2).astype(np.float32)
XF, YF = X.ravel(), Y.ravel()
NH, NI = 420, 640
UH = np.linspace(0, 1, NH)
TH = UH * 2 * np.pi
UI = np.linspace(0, 1, NI, endpoint=False)
RND = np.random.default_rng(7).random((160, 4))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def prog(t, lag=0.0):                          # cizim ilerlemesi 0..1
    return float(smooth((t - T0 - lag) / DRAW))


def pal(base, k):                              # koyu renkten beyaza dogru parlama
    k = np.asarray(k, np.float32)[..., None]
    return np.clip(base * np.minimum(k, 1) + (1 - base) * np.clip(k - 0.75, 0, None) * 1.6, 0, 1)


def heart_curve(th, s=1.0):                    # klasik kalp egrisi
    c = np.cos
    x = 16 * np.sin(th) ** 3
    y = 13 * c(th) - 5 * c(2 * th) - 2 * c(3 * th) - c(4 * th)
    return x * K * s, HY - (y + 2.54) * K * s


def inf_curve(u):                              # Bernoulli lemniskati (sonsuzluk)
    t = np.pi / 2 + 2 * np.pi * u
    d = 1 + np.sin(t) ** 2
    return A * np.cos(t) / d, IY - A * np.sin(t) * np.cos(t) / d


def head_xy(j, q):                             # 4 cizgi ucu: 2 kalp, 2 sonsuzluk
    if j == 0:
        x, y = heart_curve(np.pi * q)
    elif j == 1:
        x, y = heart_curve(2 * np.pi - np.pi * q)
    elif j == 2:
        x, y = inf_curve(q / 2)
    else:
        x, y = inf_curve(1 - q / 2)
    return float(x), float(y)


def beat(t):                                   # lub-dub kalp atisi
    if t < T_BEAT:
        return 0.0
    ph = ((t - T_BEAT) * BPM / 60) % 1
    return min(1.0, math.exp(-7 * ph) + (0.55 * math.exp(-9 * (ph - 0.22)) if ph > 0.22 else 0))


def lap_phase(t):
    tau = max(0.0, t - T_FILL)
    return 0.25 * tau + 0.0006 * tau ** 3


def nearest(px, py, mask=None):                # her hucrenin egriye en yakin noktasi
    dx = XF[:, None] - px[None, :].astype(np.float32)
    dy = YF[:, None] - py[None, :].astype(np.float32)
    D = dx * dx + dy * dy
    if mask is not None:
        D = np.where(mask[None, :], D, np.inf)
    j = D.argmin(1)
    return np.sqrt(D[np.arange(len(j)), j]).reshape(ROWS, COLS), j


def paint(lum, rgb, l, c, th=0.04, force=False):
    m = (l > th) if force else (l > np.maximum(lum, th))
    lum[m] = l[m]
    rgb[m] = c[m] if c.ndim == 3 else c


def plot(lum, rgb, x, y, v, col):
    c, r = int((x + COLS * CW / 2) // CW), int((y + ROWS * CH / 2) // CH)
    if 0 <= r < ROWS and 0 <= c < COLS and v > lum[r, c]:
        lum[r, c], rgb[r, c] = v, col


def inside(hx, hy):                            # kalbin ici (poligon doldurma)
    m = np.zeros((ROWS, COLS), np.uint8)
    pts = np.stack([(hx + COLS * CW / 2) / CW - 0.5, (hy + ROWS * CH / 2) / CH - 0.5], 1)
    cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def fill_heart(t, dh, ins, tip, top):          # kirmizi sivi alttan yukari dolar
    f = float(smooth((t - T_FILL) / 4.0))
    level = tip - (tip - top + 24) * f
    level = level + 7 * np.sin(X / 26 + t * 4) * (1 - f)
    liquid = ins & (Y > level)
    x = smooth(dh / 170)
    spec = np.exp(-(((X + 105) / 50) ** 2 + ((Y - HY + 95) / 42) ** 2))
    lum = 0.34 + 0.32 * x + 0.14 * spec
    lum = lum + 0.35 * np.exp(-(((Y - level) / 9) ** 2)) * (f < 1)
    lum = lum + 0.05 * np.random.default_rng(int(t * 8)).random(X.shape)
    return (lum * liquid).astype(np.float32), pal(SCARLET, 0.2 + 0.36 * x + 0.5 * spec)


def ripples(t, dh, ins):                       # her atista disa yayilan halkalar
    ring, n = np.zeros(X.shape, np.float32), 0
    for k in range(int(max(0, t - T_BEAT) * BPM / 60) + 1):
        age = (t - T_BEAT) - k * 60 / BPM
        if t >= T_BEAT and 0 <= age < 1.9:
            ring += 0.42 * (1 - age / 1.9) * np.exp(-(((dh - age * 115) / 9) ** 2))
            n += 1
    return ring * ~ins, n


def particles(t, s):                           # kivilcimlar ve korlar
    out, embers = [], 0
    for j in range(4):                         # cizim sirasinda uc kivilcimlari
        for k in range(30):
            tb = T0 + DRAW * (k + RND[k, j]) / 30
            age = t - tb
            if not 0 < age < 1.1:
                continue
            x0, y0 = head_xy(j, prog(tb, 0.3 if j >= 2 else 0.0))
            ang, sp = RND[k + 30, j] * 6.283, 20 + 60 * RND[k + 60, j]
            out.append((x0 + math.cos(ang) * sp * age, y0 + math.sin(ang) * sp * age + 60 * age * age,
                        (1 - age / 1.1) ** 2, np.array([1, .93, .7] if j < 2 else [1, 1, 1], np.float32)))
    for k in range(60):                        # final patlamasi
        tb = T_FIN + (T_END - T_FIN) * RND[k + 90, 0]
        age = t - tb
        if not 0 < age < 1.4:
            continue
        if k % 2:
            x0, y0 = heart_curve(RND[k, 1] * 2 * np.pi, s)
        else:
            x0, y0 = inf_curve(RND[k, 1])
        d = math.atan2(float(y0) - HY, float(x0))
        ang, sp = d + (RND[k, 2] - 0.5) * 1.2, 60 + 120 * RND[k, 3]
        out.append((x0 + math.cos(ang) * sp * age, y0 + math.sin(ang) * sp * age + 40 * age * age,
                    (1 - age / 1.4) ** 2, np.array([1, .8, .55], np.float32)))
    sparks = len(out)
    if t >= T_FILL + 1:                        # kalpten yukari yukselen korlar
        for k in range(40):
            P = 3 + 2 * RND[k, 1]
            age = (t - T_FILL - RND[k, 2] * P) % P
            v = math.sin(math.pi * age / P) * 0.85
            x = (RND[k, 0] - 0.5) * 360 + 14 * math.sin(age * 2 + k)
            y = HY + 150 - 200 * RND[k, 3] - (40 + 30 * RND[k, 3]) * age
            if v > 0.05:
                embers += 1
                out.append((x, y, v, np.array([1, .5, .15], np.float32)))
    return out, sparks, embers


def art(t):
    pH, pI = prog(t), prog(t, 0.3)
    b = beat(t)
    kick = 0.05 * math.exp(-4 * (t - T_FIN)) if t > T_FIN else 0.0
    s = 1 + 0.05 * b + kick
    lum = np.zeros((ROWS, COLS), np.float32)
    rgb = np.zeros((ROWS, COLS, 3), np.float32)
    hx, hy = heart_curve(TH, s)
    ix, iy = inf_curve(UI)
    phi = lap_phase(t)
    info = dict(heart=int(100 * pH), inf=int(100 * pI), rings=0, laps=int(max(0, phi)))
    ins = dh = None
    if pH > 0:                                 # --- kalp
        m = np.minimum(UH, 1 - UH) <= pH / 2 + 1e-6
        if pH >= 1:
            hot = np.exp(-((phi - UH) % 1) * 9)
            inten = (0.62 + 0.38 * hot) * (1 + 0.12 * b)
            col = pal(SCARLET, inten)
        else:
            age = pH / 2 - np.minimum(UH, 1 - UH)
            inten = 0.45 + 0.55 * np.exp(-age * 18)
            w = np.exp(-age * 10)[:, None]
            col = SCARLET * (1 - w) + WHITE * w
        dh, jh = nearest(hx, hy, None if pH >= 1 else m)
        if pH >= 1:
            ins = inside(hx, hy)
            if t >= T_FILL:
                fl, fc = fill_heart(t, dh, ins, hy.max(), hy.min())
                paint(lum, rgb, fl, fc, 0.0)
            ring, info["rings"] = ripples(t, dh, ins)
            paint(lum, rgb, ring, np.array([1, .35, .4], np.float32))
        f = np.clip(1 - (dh / THICK) ** 2, 0, 1)
        paint(lum, rgb, inten[jh].reshape(ROWS, COLS) * f, col[jh].reshape(ROWS, COLS, 3), 0.05)
    if pI > 0:                                 # --- sonsuzluk
        m = np.minimum(UI, 1 - UI) <= pI / 2 + 1e-6
        if pI >= 1:
            hot = np.exp(-((phi + 0.5 - UI) % 1) * 9)
            inten = (0.7 + 0.3 * hot) * (1 + 0.1 * b)
        else:
            inten = 0.5 + 0.5 * np.exp(-(pI / 2 - np.minimum(UI, 1 - UI)) * 18)
        di, ji = nearest(ix, iy, None if pI >= 1 else m)
        f = np.clip(1 - (di / THICK) ** 2, 0, 1)
        paint(lum, rgb, np.clip(inten[ji].reshape(ROWS, COLS), 0, 1) * f, np.array([.95, .97, 1], np.float32), 0.08, True)
    if t < T0 + DRAW + 0.5:                    # --- 4 cizgi ucu
        for j in range(4):
            x, y = head_xy(j, prog(t, 0.3 if j >= 2 else 0.0))
            for dx, dy, v in ((0, 0, 1), (CW, 0, .85), (0, CH, .7), (CW, CH, .6)):
                plot(lum, rgb, x + dx, y + dy, v, np.array([1, .8, .6] if j < 2 else [1, 1, 1], np.float32))
    parts, info["sparks"], info["embers"] = particles(t, s)
    for x, y, v, c in parts:
        plot(lum, rgb, x, y, v, c)
    idx = np.clip((lum * (len(RAMP) - 1) + 0.5).astype(int), 0, len(RAMP) - 1)
    idx[lum < 0.04] = 0
    info["glyphs"] = int((idx > 0).sum())
    return idx, rgb, info
# ==== /ART ====


def raster(idx, rgb):                          # karakterleri piksele cevir + isik halesi
    a = ATLAS[idx].transpose(0, 2, 1, 3).reshape(ROWS * CH, COLS * CW)
    col = cv2.resize((rgb * 255).astype(np.uint8), (COLS * CW, ROWS * CH), interpolation=cv2.INTER_NEAREST)
    img = cv2.multiply(col, cv2.merge([a, a, a]), scale=1 / 255)
    small = cv2.resize(img, (COLS * 2, ROWS * 4), interpolation=cv2.INTER_AREA)
    g1 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (COLS * CW, ROWS * CH))
    g2 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 8), (COLS * CW, ROWS * CH))
    return cv2.add(cv2.add(img, cv2.convertScaleAbs(g1, alpha=1.3)), cv2.convertScaleAbs(g2, alpha=1.0))


KW = {"def", "return", "if", "else", "elif", "for", "in", "import", "from", "as", "while", "not",
      "and", "or", "continue", "None", "True", "False", "with", "class", "break", "lambda"}
TOK = re.compile(r"(#.*$)|(\"[^\"]*\"|'[^']*')|(\b\d+\.?\d*\b)|(\b[A-Za-z_]\w*\b)|(\S)")


class Panel:                                   # kayan kod paneli (dosyanin kendi kaynagi)
    def __init__(self, path):
        lines = open(path, encoding="utf-8").read().expandtabs(4).split("\n")
        self.n, self.pad = len(lines), PH
        img = Image.new("RGB", (W, self.n * LH + 2 * self.pad))
        d = ImageDraw.Draw(img)
        f = ImageFont.truetype(FONT_R, FS)
        adv = f.getlength("M")
        for i, line in enumerate(lines):
            y = self.pad + i * LH
            d.text((20, y + 2), f"{i + 1:>3}", font=f, fill=(85, 90, 105))
            for m in TOK.finditer(line):
                g, txt = m.lastindex, m.group()
                if g == 1:
                    colr = (100, 110, 135)
                elif g == 2:
                    colr = (150, 205, 120)
                elif g == 3:
                    colr = (245, 165, 95)
                elif g == 4:
                    if txt in KW:
                        colr = (240, 105, 125)
                    elif line[:m.start()].rstrip().endswith("def"):
                        colr = (110, 175, 250)
                    elif line[m.end():m.end() + 1] == "(":
                        colr = (125, 185, 240)
                    else:
                        colr = (205, 210, 222)
                else:
                    colr = (205, 210, 222)
                d.text((100 + m.start() * adv, y + 2), txt, font=f, fill=colr)
        self.img = np.asarray(img)
        a = [i for i, l in enumerate(lines) if "# ==== ART" in l]
        b = [i for i, l in enumerate(lines) if "# ==== /ART" in l]
        self.a, self.b = (a[0], b[0]) if a and b else (0, self.n - 1)
        yy = np.arange(PH, dtype=np.float32)
        self.fade = (np.minimum(1, yy / 90) * np.minimum(1, (PH - yy) / 60))[:, None, None]

    def render(self, t):
        cur_f = self.a + (self.b - self.a) * min(1.0, t / T_END)
        cur = int(cur_f)
        start = int(self.pad + cur_f * LH + LH / 2 - 0.4 * PH)
        sl = self.img[start:start + PH].copy()
        y0 = self.pad + cur * LH - start
        hl = np.zeros_like(sl)
        hl[max(0, y0):max(0, y0 + LH)] = (52, 12, 16)
        hl[max(0, y0):max(0, y0 + LH), :6] = (210, 32, 48)
        return (cv2.add(sl, hl) * self.fade).astype(np.uint8)


STAR = np.random.default_rng(3).random((120, 4))


def draw_ig(d, cx, cy, s, col, w):             # Instagram benzeri simge
    r = s // 2
    d.rounded_rectangle((cx - r, cy - r, cx + r, cy + r), radius=int(s * 0.28), outline=col, width=w)
    q = int(s * 0.24)
    d.ellipse((cx - q, cy - q, cx + q, cy + q), outline=col, width=w)
    e, o = max(2, int(s * 0.06)), int(s * 0.28)
    d.ellipse((cx + o - e, cy - o - e, cx + o + e, cy - o + e), fill=col)


def hud(d, t, info, handle):
    fr, fb = ImageFont.truetype(FONT_R, 26), ImageFont.truetype(FONT_B, 26)
    dim, val = (105, 110, 128), (205, 210, 222)
    if t < T_FILL:
        scene = "spark"
        l1 = [("heart ", f"{info['heart']}%"), ("   infinity ", f"{info['inf']}%"), ("   sparks ", str(info["sparks"]))]
    elif t < T_BEAT:
        scene = "fill"
        l1 = [("fill ", f"{int(100 * smooth((t - T_FILL) / 4))}%"), ("   laps ", str(info["laps"])), ("   embers ", str(info["embers"]))]
    elif t < T_FIN:
        scene = "pulse"
        l1 = [("bpm ", str(BPM)), ("   rings ", str(info["rings"])), ("   embers ", str(info["embers"]))]
    else:
        scene = "finale"
        l1 = [("bpm ", str(BPM)), ("   laps ", str(info["laps"])), ("   sparks ", str(info["sparks"]))]
    if handle:
        d.text((60, 1146), f"{handle} · 2026", font=fr, fill=dim)
    x = 60
    for lab, v in l1:
        d.text((x, 1186), lab, font=fr, fill=dim)
        x += fr.getlength(lab)
        d.text((x, 1186), v, font=fb, fill=val)
        x += fb.getlength(v)
    d.text((60, 1226), "glyphs ", font=fr, fill=dim)
    d.text((60 + fr.getlength("glyphs "), 1226), f"{info['glyphs']:,}", font=fb, fill=val)
    gx = 60 + fr.getlength("glyphs ") + fb.getlength(f"{info['glyphs']:,}") + fr.getlength("   scene ")
    d.text((gx - fr.getlength("scene "), 1226), "scene ", font=fr, fill=dim)
    d.text((gx, 1226), scene, font=fb, fill=val)
    d.line((0, 1272, W, 1272), fill=(30, 32, 42), width=2)
    d.text((40, 1292), "$", font=fb, fill=(235, 80, 90))
    d.text((80, 1292), "py heartinf.py", font=fr, fill=val)
    d.text((W - 40 - fr.getlength("running · 60 fps"), 1292), "running · 60 fps", font=fr, fill=dim)
    d.ellipse((905, 38, 925, 58), fill=(225, 40, 50))
    d.text((940, 34), f"t {t:05.2f}s", font=fr, fill=(210, 215, 225))
    if 3.2 < t < T_END and handle:             # gezen filigran
        wx = 60 + (W - 560) * (0.5 + 0.5 * math.sin(t * 0.5))
        wy = 200 + 850 * (0.5 + 0.5 * math.sin(t * 0.37 + 1))
        draw_ig(d, int(wx) + 30, int(wy) + 30, 56, (225, 228, 235), 5)
        d.text((wx + 80, wy + 12), handle.upper(), font=fb, fill=(225, 228, 235))


def make_endcard(handle):
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    draw_ig(d, W // 2, 900, 230, (245, 245, 250), 15)
    f = ImageFont.truetype(FONT_B, 40)
    d.text((W // 2, 1080), handle, font=f, fill=(235, 235, 240), anchor="mm")
    return np.asarray(im).astype(np.float32)


class Renderer:
    def __init__(self, handle):
        self.handle, self.panel, self.end = handle, Panel(os.path.abspath(__file__)), make_endcard(handle)

    def frame(self, t):
        idx, rgb, info = art(t)
        cvs = np.zeros((H, W, 3), np.uint8)
        for x, y, ph, _ in STAR:
            bb = int(25 + 70 * (0.5 + 0.5 * math.sin(t * 1.7 + ph * 20)))
            cv2.circle(cvs, (int(x * W), int(y * 1130)), 1, (bb, bb, int(bb * 1.1)), -1)
        big = cv2.resize(raster(idx, rgb), (W, ART_H), interpolation=cv2.INTER_LINEAR)
        cvs[ART_Y:ART_Y + ART_H] = cv2.add(cvs[ART_Y:ART_Y + ART_H], big)
        cvs[CODE_Y:CODE_Y + PH] = self.panel.render(t)
        pil = Image.fromarray(cvs)
        hud(ImageDraw.Draw(pil), t, info, self.handle)
        out = np.asarray(pil)
        if t > T_END:                          # kapanis: kart (handle varsa) ya da siyaha sonme
            a = float(smooth((t - T_END) / 0.8))
            if self.handle:
                out = np.clip(out * (1 - 0.88 * a) + self.end * a, 0, 255).astype(np.uint8)
            else:
                out = (out * (1 - a)).astype(np.uint8)
        return out


def main():
    ap = argparse.ArgumentParser(description="ASCII kalp + sonsuzluk Reels videosu")
    ap.add_argument("--out", default="heartinf.mp4")
    ap.add_argument("--handle", default="", help="istege bagli: filigran ve kapanis kartinda hesap adi (bos = hicbir yazi yok)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--preview", type=float, nargs="*", help="sadece bu saniyelerin PNG karesini yaz")
    a = ap.parse_args()
    r = Renderer(a.handle)
    if a.preview:
        for t in a.preview:
            Image.fromarray(r.frame(t)).save(f"preview_{t:05.2f}.png")
        return
    n = int(DUR * a.fps)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(r.frame(i / a.fps).tobytes())
        if i % a.fps == 0:
            print(f"\r{i / a.fps:4.0f}/{DUR:.0f} sn", end="", flush=True)
    p.stdin.close()
    p.wait()
    print(f"\nHazir: {a.out}")


if __name__ == "__main__":
    main()
