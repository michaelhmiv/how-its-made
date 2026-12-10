"""Shared engine base (adapted from the map-story-collage skill's scene.py):
timing/cue machinery, the piece registry, paper sheets, clippings, tags, sfx bookkeeping."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import json, math, functools
import numpy as np, cv2
from PIL import Image, ImageDraw
from lib import *
import figures as fg

VO_START = 4
T = json.load(open(os.path.join(HERE, "timing.json")))
WORDS, SPANS_B = T["words"], T["beats"]
DUR = int(math.ceil((T["duration"] + 1.3) * FPS)) + VO_START


def beat_words(b):
    lo = SPANS_B[b]; hi = SPANS_B[b + 1] if b + 1 < len(SPANS_B) else 99
    return [w for w in WORDS if lo <= w["span"] < hi]


def cue(b, word, off=0, nth=0):
    ws = [w for w in beat_words(b) if w["w"].startswith(word.lower())]
    if not ws: raise SystemExit(f"cue word not found in beat {b}: {word}")
    return ws[nth]["f"] + VO_START + off


STARTS = [0] + [beat_words(b)[0]["f"] + VO_START - 6 for b in range(1, len(SPANS_B))]
ENDS = STARTS[1:] + [DUR]
SFX = []   # (name, frame, volume)


def sfx(name, at, vol=1.0):
    SFX.append((name, int(at), vol))


# ------------------------------------------------------------------ pieces (built once)
def piece_from(pic, scale, ht=True, tint=None, seed=1, edge=7):
    g, m, pts = pic
    c = cutout(g, m, edge=edge if ht else 0, ht=ht, tint=tint, seed=seed, shadow=True)
    pad = (edge if ht else 0) + 24
    if scale != 1: c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return {"img": c, "pts": {k: ((x + pad) * scale, (y + pad) * scale) for k, (x, y) in pts.items()}}


P = {}


def build_pieces():
    P["worker"] = piece_from(fg.worker(), 0.92, seed=2)
    P["slab"] = piece_from(fg.slab(), 1.0, seed=3)
    P["sheetroll"] = piece_from(fg.sheetroll(), 1.05, seed=4)
    P["slug"] = piece_from(fg.slug(), 1.0, seed=5)
    P["ram"] = piece_from(fg.ram(), 1.0, seed=6)
    P["ball"] = piece_from(fg.ball(), 1.0, seed=7)
    P["ball_ring"] = piece_from(fg.ball_ring(), 1.05, seed=8)
    P["ring"] = piece_from(fg.ring(), 1.0, seed=9)
    P["drum"] = piece_from(fg.drum(), 1.0, seed=10)
    P["spring"] = piece_from(fg.spring(), 1.0, seed=11)
    P["clock"] = piece_from(fg.clock(), 0.9, seed=12)


def pt(name, cx, cy, ang, key):
    """Screen position of a named point on a placed piece."""
    pc = P[name]; h, w = pc["img"].shape[:2]; x, y = pc["pts"][key]
    vx, vy = x - w / 2, y - h / 2; a = math.radians(ang)
    return (cx + vx * math.cos(a) + vy * math.sin(a), cy - vx * math.sin(a) + vy * math.cos(a))


@functools.lru_cache(None)
def block(w, h, seed, shape="rect"):
    return paint_block(w, h, seed, shape=shape)


@functools.lru_cache(None)
def grid(w, h, seed):
    return grid_panel(w, h, seed)


@functools.lru_cache(None)
def plain_sheet(w, h, seed, color="beige"):
    return sheet(w, h, {"beige": BEIGE, "paper": PAPERW, "news": np.array([232, 227, 214], np.float32)}[color], seed)


def wrap(text, fnt, size, width):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if text_w(t, fnt, size) <= width: cur = t
        else: lines.append(cur); cur = w_
    lines.append(cur); return lines


@functools.lru_cache(None)
def clipping(headline, dek, body, w=400, seed=1):
    pad = 26; hsz, dsz, bsz = 27, 17, 13.5
    hl = wrap(headline.upper(), "serifb", hsz, w - 40); dl = wrap(dek, "italic", dsz, w - 40)
    colw = (w - 40 - 16) / 2
    bl = wrap(body, "serif", int(bsz), colw)
    half = (len(bl) + 1) // 2
    h = int(22 + len(hl) * hsz * 1.08 + 10 + len(dl) * dsz * 1.25 + 14 + half * bsz * 1.4 + 26)
    s = sheet(w, h, np.array([232, 226, 212], np.float32), seed)
    im = Image.new("L", s.shape[1::-1], 0); d = ImageDraw.Draw(im)
    y = pad + 18
    d.line([(pad + 20, pad + 10), (pad + w - 20, pad + 10)], fill=200, width=2)
    for l in hl: d.text((pad + 20, y), l, font=font("serifb", hsz), fill=255); y += hsz * 1.08
    y += 8
    for l in dl: d.text((pad + 20, y), l, font=font("italic", dsz), fill=230); y += dsz * 1.25
    y += 10; d.line([(pad + 20, y - 4), (pad + w - 20, y - 4)], fill=160, width=1)
    for ci in range(2):
        yy = y; x0 = pad + 20 + ci * (colw + 16)
        lines = bl[ci * half:(ci + 1) * half]
        for li, l in enumerate(lines):
            ws = l.split(); last = (li == len(lines) - 1 and ci == 1)
            if len(ws) > 1 and not last:   # justify
                tw = sum(font("serif", int(bsz)).getlength(x) for x in ws); gap = (colw - tw) / (len(ws) - 1); xx = x0
                for x in ws: d.text((xx, yy), x, font=font("serif", int(bsz)), fill=215); xx += font("serif", int(bsz)).getlength(x) + gap
            else:
                d.text((x0, yy), l, font=font("serif", int(bsz)), fill=215)
            yy += bsz * 1.4
    a = np.asarray(im, np.float32) / 255
    s[..., :3] = s[..., :3] * (1 - a[..., None]) + INK * a[..., None]
    return s


@functools.lru_cache(None)
def fig_tag(text, size=24):
    t = text_img(text, "elite", size, (29, 28, 32), 3, False)
    th, tw = t.shape[:2]
    s = sheet(tw + 10, th - 4, YEL, len(text) * 7, shadow=False, deckle=1.2)
    blend_local(s, t, 26 + 5 - 6, 26 - 2 - 6 + 2)
    return s


def circle(cx, cy, rx, ry, seed=1, rot=-6):
    return [ellipse_pts(cx, cy, rx, ry, rot=rot, seed=seed)]


def arrow(ctrl, head=28):
    return arrow_strokes(spline(ctrl, 18), head)
