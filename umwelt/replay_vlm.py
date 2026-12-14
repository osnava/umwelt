"""Replay a live.py recording through the demo question (NOW / WHY / NEXT) and score NEXT against
where the LiDAR actually saw the person go. Needs vLLM on :8010 (agent/launch_vllm.sh); no
camera, LiDAR or detector — the recording's fusion.jsonl and frames/ stand in for them.

    python3 replay_vlm.py RUN_DIR [RUN_DIR ...] --out DIR [--every 6] [--ahead 2]

Truth for NEXT: the asked-about track's position `--ahead` s later (same id and generation).
Under STILL_M of motion it is 'staying'; otherwise the larger of the radial and lateral change
decides toward / away / left / right. A question is asked only when that future sample exists.
"""
import argparse
import json
import math
import os
import re

import cv2

import fusion
import live

STILL_M = 0.3                       # less motion than this in --ahead s counts as staying
WORDS = ('uncertain', 'toward', 'away', 'left', 'right', 'staying')


def truth(hist, t, ahead):
    """(category, dr, dy) for a track's samples [(t, range_m, bearing_deg)], or None."""
    a = min(hist, key=lambda s: abs(s[0] - t))
    b = min(hist, key=lambda s: abs(s[0] - (t + ahead)))
    if abs(a[0] - t) > 0.3 or abs(b[0] - (t + ahead)) > 0.5:
        return None
    (_, ya), (_, yb) = live._xy_m(a[1], a[2]), live._xy_m(b[1], b[2])
    dr, dy = b[1] - a[1], yb - ya
    if max(abs(dr), abs(dy)) < STILL_M:
        cat = 'staying'
    elif abs(dr) >= abs(dy):
        cat = 'toward' if dr < 0 else 'away'
    else:
        cat = 'left' if dy > 0 else 'right'
    return cat, round(dr, 2), round(dy, 2)


def said(text):
    """The NEXT line's first direction word ('stay' counts as staying), or None if malformed."""
    m = re.search(r'NEXT\W*(.*)', text, re.S)                # upper case: 'next to' in WHY is not it
    if not m:
        return None
    words = re.findall(r'[a-z]+', m.group(1).lower())
    for w in words:
        for k in WORDS:
            if w.startswith(k[:4]):
                return k
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=float, default=6.0, help='s between questions (the demo cooldown)')
    ap.add_argument('--ahead', type=float, default=2.0, help='s ahead NEXT is scored at')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for run in a.runs:
        summary = json.load(open(os.path.join(run, 'summary.json')))
        rig = fusion.Rig(summary['rig'])
        hfov = 2 * math.degrees(math.atan(rig.width / 2 / rig.fx))
        recs = [json.loads(line) for line in open(os.path.join(run, 'fusion.jsonl'))]
        tracks = {}                                         # the whole run's paths, for truth only
        for r in recs:
            for d in r['dets']:
                if d['track'] and d['range_m'] is not None:
                    tracks.setdefault(tuple(d['track']), []).append((r['t'], d['range_m'], live._centre_deg(d['span_deg'])))
        v = live.VLM(os.path.join(a.out, 'vlm.jsonl'), hfov, periodic=True)
        if not v.up:
            raise SystemExit('vLLM is not serving on :8010')
        last = -1e9
        for r in recs:
            v._remember(r)                                  # the prompt sees only the past, as live
            if r['t'] - last < a.every:
                continue
            prompt, about = live.build_prompt(r, [], 'periodic', hfov, 640, 360, v.hist)
            gt = about and truth(tracks[tuple(about)], r['t'], a.ahead)
            if not gt:
                continue
            last = r['t']
            img = cv2.imread(os.path.join(run, 'frames', f"{r['frame']:06d}.jpg"))
            k = math.sqrt(live.VLM_PIXELS / (img.shape[0] * img.shape[1]))
            small = cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
            jpg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            v.n += 1
            n_err = v.errors
            v._work({'n': v.n, 'run': os.path.basename(run.rstrip('/')), 'frame': r['frame'], 't': r['t'],
                     'reason': 'periodic', 'about': about, 'prompt': prompt}, jpg)
            out = json.loads(open(os.path.join(a.out, 'vlm.jsonl')).read().splitlines()[-1])
            text = out.get('text', '')
            row = {'run': out['run'], 't': r['t'], 'about': about, 'history': 'TRACK' in prompt,
                   'ok': v.errors == n_err, 'finish': out.get('finish'),
                   'prompt_tokens': (out.get('usage') or {}).get('prompt_tokens'),
                   'completion_tokens': (out.get('usage') or {}).get('completion_tokens'), 's': out['s'],
                   'format': all(w in text for w in ('NOW', 'WHY', 'NEXT')),
                   'truth': gt[0], 'dr': gt[1], 'dy': gt[2], 'said': said(text), 'text': text}
            rows.append(row)
            print(json.dumps({k: row[k] for k in ('run', 't', 'ok', 'prompt_tokens', 'format', 'truth', 'said')}), flush=True)
    with open(os.path.join(a.out, 'replay.jsonl'), 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    answered = [r for r in rows if r['said'] not in (None, 'uncertain')]
    pt = [r['prompt_tokens'] for r in rows if r['prompt_tokens']]
    s = {'questions': len(rows), 'ok': sum(r['ok'] for r in rows), 'format_ok': sum(r['format'] for r in rows),
         'with_history': sum(r['history'] for r in rows), 'prompt_tokens_max': max(pt) if pt else None,
         'completion_tokens_max': max((r['completion_tokens'] or 0) for r in rows) if rows else None,
         'latency_s_max': max((r['s'] for r in rows), default=None),
         'next_uncertain': sum(r['said'] == 'uncertain' for r in rows), 'next_unparsed': sum(r['said'] is None for r in rows),
         'next_correct': sum(r['said'] == r['truth'] for r in answered), 'next_answered': len(answered),
         'truth_counts': {c: sum(r['truth'] == c for r in rows) for c in WORDS[1:]},
         'said_counts': {c: sum(r['said'] == c for r in rows) for c in WORDS}}
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(s, f, indent=1)
    print(json.dumps(s), flush=True)


if __name__ == '__main__':
    main()
