"""Build timing.json from a script.txt + vo/words.json (per-word timings from the TTS pass).
Usage: python3 timing_from_words.py [tempo]   — tempo = the atempo applied to vo.mp3 (default 1.12).
Words are assigned to script lines sequentially; word frames are at 30 fps in the FINAL audio timeline."""
import json, re, sys
tempo = float(sys.argv[1]) if len(sys.argv) > 1 else 1.12
words_src = json.load(open('vo/words.json'))
lines = [l.rstrip('\n') for l in open('script.txt') if l.strip()]
counts = [len(l.replace('"', '').split()) for l in lines]
assert sum(counts) == len(words_src), (sum(counts), len(words_src))
words, spans, idx = [], [], 0
for li, (line, n) in enumerate(zip(lines, counts)):
    chunk = words_src[idx:idx + n]; idx += n
    spans.append((round(chunk[0]['start'] / tempo, 3), round(chunk[-1]['end'] / tempo, 3), line))
    for w in chunk:
        t = w['start'] / tempo
        words.append({"w": re.sub(r"[^a-z0-9]", "", w['w'].lower()), "raw": w['w'], "t": round(t, 3), "f": round(t * 30), "span": li})
import subprocess
dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', 'vo.mp3'],
                           capture_output=True, text=True).stdout)
json.dump({"words": words, "beats": list(range(len(lines))), "spans": spans, "duration": round(dur, 2)}, open('timing.json', 'w'), indent=1)
print('timing.json:', len(spans), 'spans,', len(words), 'words, duration', round(dur, 2))
