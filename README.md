# How It's Made — collage edition

Vertical (1080×1920) "How It's Made" shorts drawn **entirely in code** — no AI
image or video generation. Each episode lives on one factory cross-section
drawn on engraved paper; a camera travels down the production line while the
narration walks the real manufacturing process. Halftone cut-outs, marker ink,
yellow paint, ransom-note numbers.

## Layout

- `engine/` — the shared renderer (paper/halftone/ink primitives, timing and
  cue machinery, render + QC sheet tools). Identical for every episode.
- `episodes/<slug>/` — one folder per episode: `script.txt` (narration),
  `vo.mp3` (recorded narration), `timing.json` (word timings), and the three
  files that make the episode itself: `stage.py` (the factory), `figures.py`
  (the props), `factoryscene.py` (camera + beats).
- `fonts/` — the five Google Fonts the look uses (OFL 1.1, see fonts/README.md).

## Rendering

Rendering runs on GitHub Actions (free for public repos): Actions tab →
**Render episode** → pick the episode → the finished MP4 and a contact sheet
land as a run artifact.

Locally: copy `engine/*.py`, one episode's files, and `fonts/` into a scratch
folder, then `python3 render.py` → `out/how-its-made.mp4`.
QC stills: `python3 sheet.py 60,260,420 sheet.png`.

## Making a new episode

1. Research the real process; write `script.txt` — one short sentence per beat.
2. Record the narration and build `timing.json`
   (`engine/timing_from_words.py` converts the narrator's word timings).
3. Draw the factory in `stage.py`, the props in `figures.py`, and choreograph
   the beats in `factoryscene.py` against the narration's spoken words.
4. Contact-sheet every beat, fix what you see, then dispatch the render.

Episodes so far: **bouncy-balls** (polybutadiene → press → Saturn ring) and
**pencils** (graphite + clay → cedar sandwich → ferrule).
