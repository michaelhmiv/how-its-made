"""Code-drawn factory props for the How It's Made collage. Each returns (gray, mask, points)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import math
import numpy as np, cv2
from PIL import Image, ImageDraw

S = 2   # supersample


class Pic:
    """Grayscale painter: shapes are filled with a value field (constant or gradient), drawn in order."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.g = np.ones((h * S, w * S), np.float32); self.m = np.zeros((h * S, w * S), np.float32)
        yy, xx = np.mgrid[0:h * S, 0:w * S].astype(np.float32); self.xx, self.yy = xx / S, yy / S

    def shape(self, draw_fn, value, blur=0.6, into_mask=True, opacity=1.0):
        im = Image.new("L", (self.w * S, self.h * S), 0); d = ImageDraw.Draw(im)
        draw_fn(d, S)
        m = np.asarray(im, np.float32) / 255
        if blur: m = cv2.GaussianBlur(m, (0, 0), blur * S)
        v = value(self.xx, self.yy) if callable(value) else value
        m = m * opacity
        self.g = self.g * (1 - m) + v * m
        if into_mask: self.m = np.maximum(self.m, m)
        return m

    def poly(self, pts, value, **k):
        return self.shape(lambda d, s: d.polygon([(x * s, y * s) for x, y in pts], fill=255), value, **k)

    def ell(self, cx, cy, rx, ry, value, **k):
        return self.shape(lambda d, s: d.ellipse([(cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s], fill=255), value, **k)

    def line(self, pts, width, value, **k):
        k.setdefault("into_mask", False)
        return self.shape(lambda d, s: d.line([(x * s, y * s) for x, y in pts], fill=255, width=int(width * s), joint="curve"), value, **k)

    def shade(self, mask, field, amt):
        """Darken (amt>0) inside mask by a field 0..1."""
        self.g = np.clip(self.g - amt * field * mask, 0, 1)

    def grain_strokes(self, mask, n, length, value, width=1, seed=1, ang=None):
        r = np.random.default_rng(seed); im = Image.new("L", (self.w * S, self.h * S), 0); d = ImageDraw.Draw(im)
        ys, xs = np.nonzero(mask > 0.5)
        if not len(xs): return
        for i in r.integers(0, len(xs), n):
            x, y = xs[i] / S, ys[i] / S; a = r.uniform(0, math.pi) if ang is None else ang + r.normal(0, 0.25)
            l = r.uniform(.5, 1) * length
            d.line([(x * S, y * S), ((x + math.cos(a) * l) * S, (y + math.sin(a) * l) * S)], fill=255, width=int(width * S))
        m = cv2.GaussianBlur(np.asarray(im, np.float32) / 255, (0, 0), 0.5 * S) * mask
        self.g = self.g * (1 - m) + value * m

    def done(self):
        g = cv2.resize(self.g, (self.w, self.h), interpolation=cv2.INTER_AREA)
        m = cv2.resize(self.m, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return np.clip(g, 0, 1), np.clip(m, 0, 1)


def lin(x0, y0, x1, y1, v0, v1):
    """Linear gradient value field from point 0 (v0) to point 1 (v1)."""
    def f(xx, yy):
        dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
        t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / L2, 0, 1)
        return v0 + (v1 - v0) * t
    return f


def rad(cx, cy, r, v0, v1):
    def f(xx, yy):
        t = np.clip(np.hypot(xx - cx, yy - cy) / r, 0, 1)
        return v0 + (v1 - v0) * t
    return f



# =============================================================== factory props
def worker():
    """A factory worker, right arm extended pointing forward. Points: hand, head."""
    w, h = 420, 600; p = Pic(w, h)
    # legs + boots
    p.poly([(150, 380), (205, 380), (200, 545), (150, 545)], 0.34)
    p.poly([(225, 380), (278, 380), (285, 545), (232, 545)], 0.34)
    p.ell(168, 562, 42, 16, 0.16); p.ell(268, 562, 42, 16, 0.16)
    # torso (overalls) + shirt
    p.poly([(140, 190), (290, 190), (300, 395), (132, 395)], lin(0, 190, 0, 395, 0.42, 0.32))
    p.poly([(140, 190), (290, 190), (286, 250), (144, 250)], 0.62)          # shirt chest
    p.poly([(168, 190), (196, 190), (196, 300), (168, 300)], 0.3)           # straps
    p.poly([(238, 190), (266, 190), (266, 300), (238, 300)], 0.3)
    # left arm down
    p.poly([(128, 205), (158, 200), (150, 330), (122, 335)], 0.6)
    p.ell(132, 348, 17, 20, 0.72)
    # right arm extended, pointing
    p.poly([(292, 205), (322, 200), (368, 268), (344, 286), (300, 245)], 0.6)
    p.ell(360, 282, 20, 15, 0.72)
    p.poly([(372, 272), (398, 266), (400, 278), (374, 284)], 0.72)          # pointing finger
    # neck + head
    p.poly([(192, 140), (240, 140), (238, 196), (194, 196)], 0.66)
    p.ell(216, 96, 58, 66, rad(196, 70, 90, 0.78, 0.62))
    p.ell(160, 100, 10, 16, 0.7); p.ell(272, 100, 10, 16, 0.7)               # ears
    # cap
    p.shape(lambda d, s: d.pieslice([(158 * s, 18 * s), (274 * s, 130 * s)], 180, 360, fill=255), 0.22)
    p.poly([(268, 62), (322, 70), (320, 84), (266, 78)], 0.22)              # brim
    # face
    p.ell(196, 98, 5, 7, 0.12); p.ell(238, 98, 5, 7, 0.12)
    p.line([(204, 138), (216, 144), (232, 136)], 4, 0.2)
    g, m = p.done()
    return g, m, {"hand": (388, 276), "head": (216, 96)}


def slab():
    """A stack of sticky raw-rubber slabs."""
    w, h = 540, 280; p = Pic(w, h)
    for i, (y, v) in enumerate([(168, 0.8), (104, 0.84), (42, 0.88)]):
        x0 = 30 + (i % 2) * 22
        p.shape(lambda d, s, y=y, x0=x0: d.rounded_rectangle([(x0 * s, y * s), ((x0 + 470) * s, (y + 62) * s)], 18 * s, fill=255),
                lin(0, y, 0, y + 62, v, v - 0.1))
    p.ell(120, 244, 16, 22, 0.8); p.ell(430, 240, 12, 18, 0.82)             # sticky drips
    g, m = p.done(); return g, m, {}


def sheetroll():
    """A thick rubber sheet wrapping over a roller."""
    w, h = 560, 340; p = Pic(w, h)
    p.ell(140, 180, 118, 118, rad(140, 180, 118, 0.55, 0.3))
    p.ell(140, 180, 34, 34, 0.25)
    p.poly([(140, 66), (468, 122), (468, 218), (140, 292)], lin(0, 66, 0, 292, 0.8, 0.66))
    p.line([(140, 66), (468, 122)], 5, 0.4); p.line([(140, 292), (468, 218)], 5, 0.4)
    g, m = p.done(); return g, m, {}


def slug():
    """One chunky rubber slug (a short cylinder)."""
    w, h = 130, 150; p = Pic(w, h)
    p.poly([(14, 34), (116, 34), (116, 128), (14, 128)], lin(0, 34, 0, 128, 0.66, 0.5))
    p.ell(65, 34, 51, 20, 0.82)
    p.ell(65, 128, 51, 14, 0.45)
    g, m = p.done(); return g, m, {}


def ram():
    """The press ram: top block, rods, platen and the dome of the top mold half. Point: dome."""
    w, h = 480, 330; p = Pic(w, h)
    p.poly([(30, 16), (450, 16), (450, 90), (30, 90)], lin(0, 16, 0, 90, 0.48, 0.36))
    p.poly([(90, 90), (118, 90), (118, 150), (90, 150)], 0.3)
    p.poly([(362, 90), (390, 90), (390, 150), (362, 150)], 0.3)
    p.poly([(70, 150), (410, 150), (410, 195), (70, 195)], 0.4)
    p.ell(240, 195, 98, 92, rad(240, 180, 100, 0.34, 0.2))                  # dome underside
    g, m = p.done(); return g, m, {"dome": (240, 287)}


def ball(r=115):
    w = h = r * 2; p = Pic(w, h)
    p.ell(r, r, r - 2, r - 2, rad(r - 34, r - 38, r * 1.25, 0.88, 0.52))
    p.ell(r - 36, r - 42, 26, 18, 0.96, into_mask=False)
    g, m = p.done(); return g, m, {}


def ball_ring():
    """A ball wearing its thin Saturn ring of flash."""
    w, h = 340, 260; p = Pic(w, h)
    p.ell(170, 148, 162, 52, 0.5)                                           # ring behind
    p.ell(170, 128, 96, 96, rad(136, 92, 120, 0.88, 0.52))                  # the ball
    p.ell(134, 92, 24, 16, 0.96, into_mask=False)
    th = np.linspace(0.05, np.pi - 0.05, 40)                                # ring front arc
    p.line([(170 + 160 * math.cos(t), 148 + 50 * math.sin(t)) for t in th], 13, 0.5)
    g, m = p.done(); return g, m, {}


def ring():
    """The trimmed-off flash ring on its own."""
    w, h = 280, 110; p = Pic(w, h)
    p.ell(140, 55, 132, 48, 0.52)
    g, m = p.done()
    yy, xx = np.mgrid[0:h, 0:w]
    hole = ((xx - 140) / 84) ** 2 + ((yy - 55) / 24) ** 2 < 1
    m = m.copy(); m[hole] = 0; g = g.copy(); g[hole] = 1.0
    return g, m, {}


def drum():
    """A polishing drum: dark window, balls tumbling inside."""
    w = h = 430; p = Pic(w, h)
    p.ell(215, 215, 208, 208, rad(215, 215, 210, 0.55, 0.38))
    p.ell(215, 215, 152, 152, 0.22)
    r = np.random.default_rng(8)
    for _ in range(7):
        x, y = 215 + r.uniform(-95, 95), 215 + r.uniform(-95, 95)
        rr = r.uniform(24, 36)
        p.ell(x, y, rr, rr, rad(x - 8, y - 10, rr * 1.3, 0.88, 0.6))
    p.ell(215, 215, 26, 26, 0.45)
    for k in range(8):
        a = k * math.pi / 4
        p.ell(215 + 182 * math.cos(a), 215 + 182 * math.sin(a), 10, 10, 0.25)
    g, m = p.done(); return g, m, {}


def spring():
    """A coil spring, stretched wide."""
    w, h = 400, 170; p = Pic(w, h)
    xs = np.linspace(26, 374, 160)
    pts = [(x, 85 + 52 * math.sin((x - 26) / 348 * math.pi * 7)) for x in xs]
    p.line(pts, 17, 0.32)
    p.poly([(6, 30), (26, 30), (26, 140), (6, 140)], 0.3)
    p.poly([(374, 30), (394, 30), (394, 140), (374, 140)], 0.3)
    g, m = p.done(); return g, m, {}


def clock():
    """A plain wall clock."""
    w = h = 250; p = Pic(w, h)
    p.ell(125, 125, 120, 120, 0.28)
    p.ell(125, 125, 102, 102, 0.93)
    for k in range(12):
        a = k * math.pi / 6
        p.ell(125 + 86 * math.cos(a), 125 + 86 * math.sin(a), 5, 5, 0.3)
    p.line([(125, 125), (125, 62)], 9, 0.15)
    p.line([(125, 125), (168, 142)], 9, 0.15)
    p.ell(125, 125, 9, 9, 0.15)
    g, m = p.done(); return g, m, {}
