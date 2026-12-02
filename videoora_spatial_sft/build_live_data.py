"""Build full LIVE-YT-VC train/dev datasets for both geometry arms.

Pipeline is byte-compatible with portrait_fix_20261021/prepare_data.py:
PyAV decode by frame index -> reformat to 640-long-side (32-aligned) rgb24 -> PNG.

Arm A rows: ratio [9,16], response {"crop_center":[x,500]} (x = human box center, per-mille).
Arm B rows: same PNG, transposed view at train time (ratio [16,9]),
response {"crop_center":[500,y]} where y = original x center per-mille.
Split: video-level, 200 DEV stratified by num_scenes (seed fixed), 1600 train,
the 37 legacy videos are forced into train.
"""
from pathlib import Path
import argparse, ast, csv, hashlib, json, random, sys
from multiprocessing import Pool

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'method'))

CSV_PATH = None
VIDEO_DIR = None
OUT = None
LEGACY_TRAIN = None
SPLIT_SEED = 20261023
N_DEV = 200
FRAMES = list(range(0, 175, 6))  # frame0..frame174 -> 30 frames


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8388608), b''):
            h.update(b)
    return h.hexdigest()


def load_csv():
    rows = {}
    with CSV_PATH.open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            video = r['video']
            boxes = {}
            for fr in FRAMES:
                boxes[fr] = ast.literal_eval(r[f'frame{fr}'])
            rows[video] = dict(num_scenes=int(r['num_scenes']), boxes=boxes)
    return rows


def make_split(rows):
    old = json.loads(LEGACY_TRAIN.read_text())
    legacy = sorted({r['source_filename'].replace('.mp4', '') for r in old})
    videos = sorted(rows.keys(), key=lambda v: int(v.replace('video', '')))
    missing = [v for v in legacy if v not in rows]
    assert not missing, f'legacy videos missing from CSV: {missing}'
    legacy_set = set(legacy)
    strata = {}
    for v in videos:
        if v in legacy_set:
            continue
        strata.setdefault(rows[v]['num_scenes'], []).append(v)
    rng = random.Random(SPLIT_SEED)
    # largest-remainder proportional allocation per stratum
    total = sum(len(s) for s in strata.values())
    quotas = {k: N_DEV * len(s) / total for k, s in strata.items()}
    dev = []
    for k, s in sorted(strata.items()):
        rng.shuffle(s)
        dev.extend(s[:int(quotas[k])])
    remaining = N_DEV - len(dev)
    leftovers = sorted(((quotas[k] - int(quotas[k]), k) for k in strata), reverse=True)
    used = set(dev)
    for _, k in leftovers:
        if remaining <= 0:
            break
        for v in strata[k]:
            if v not in used:
                dev.append(v)
                used.add(v)
                remaining -= 1
                break
    assert len(dev) == N_DEV, len(dev)
    dev_set = set(dev)
    train = [v for v in videos if v not in dev_set]
    assert len(train) == 1600 and legacy_set <= set(train)
    assert not (dev_set & legacy_set)
    return train, sorted(dev, key=lambda v: int(v.replace('video', ''))), legacy


def target_size(W, H):
    return (max(32, round(W * 640 / max(W, H) / 32) * 32),
            max(32, round(H * 640 / max(W, H) / 32) * 32))


def decode_video(job):
    """Decode wanted frames of one video, save PNGs, return row fragments."""
    from video import to_rgb
    from PIL import Image
    video, boxes = job
    source = VIDEO_DIR / f'{video}.mp4'
    src_sha = sha(source)
    out_rows = []
    with av_open(str(source)) as c:
        st = c.streams.video[0]
        st.codec_context.thread_count = 2
        W, H = st.width, st.height
        tw, th = target_size(W, H)
        wanted = dict(boxes)
        last = max(wanted)
        for i, frame in enumerate(c.decode(st)):
            if i in wanted:
                rgb = to_rgb(frame, tw, th, frame_id=i)
                rel = f'images/shared/{video}_{i:03d}.png'
                p = OUT / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(p)
                out_rows.append(dict(video=video, frame_id=i, image=rel,
                                     image_sha256=sha(p), original_size=[W, H],
                                     source_video_sha256=src_sha,
                                     box=wanted[i]))
            if i >= last:
                break
    return video, src_sha, out_rows


def av_open(path):
    import av
    return av.open(path)


def center_per_mille(box, W, H, ratio):
    """Project human box center onto the max feasible window center range."""
    cx = (box['left'] + box['right']) / 2
    cy = (box['top'] + box['bottom']) / 2
    w = min(W, H * ratio[0] / ratio[1])
    h = w * ratio[1] / ratio[0]
    cx = min(max(cx, w / 2), W - w / 2)
    cy = min(max(cy, h / 2), H - h / 2)
    return round(cx / W * 1000), round(cy / H * 1000)


def main():
    global CSV_PATH, VIDEO_DIR, OUT, LEGACY_TRAIN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True,
                        help='LIVE-YT-VC root containing study_videos/ and video_bbox_labels.csv')
    parser.add_argument('--legacy-train', type=Path, required=True,
                        help='legacy_train_a.json used for split and consistency checks')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    assert not args.out.exists(), 'Use a new output directory'
    CSV_PATH = args.dataset_root / 'video_bbox_labels.csv'
    VIDEO_DIR = args.dataset_root / 'study_videos'
    OUT = args.out
    LEGACY_TRAIN = args.legacy_train
    rows = load_csv()
    assert len(rows) == 1800, len(rows)
    train_v, dev_v, legacy = make_split(rows)
    (OUT / 'images/shared').mkdir(parents=True, exist_ok=True)

    jobs = []
    for split, vlist in (('train', train_v), ('dev', dev_v)):
        for v in vlist:
            jobs.append((v, rows[v]['boxes'], split))
    # job carries split for row tagging
    results = []
    with Pool(args.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(_decode_job, jobs), 1):
            results.append(r)
            if n % 100 == 0 or n == len(jobs):
                print(f'DECODED {n}/{len(jobs)}', flush=True)

    all_rows = {'train': {'a': [], 'b': []}, 'dev': {'a': [], 'b': []}}
    video_sha = {}
    for video, src_sha, split, frags in results:
        video_sha[video] = src_sha
        for fr in frags:
            W, H = fr['original_size']
            box = fr['box']
            x, y = center_per_mille(box, W, H, (9, 16))
            base = dict(id=f"{video}-frame{fr['frame_id']}", group=video, split=split,
                        image_sha256=fr['image_sha256'], original_size=[W, H],
                        frame_id=fr['frame_id'], source_video_sha256=src_sha,
                        human_raw_crop_original_pixels=box, image=fr['image'],
                        source_filename=f'{video}.mp4')
            row_a = dict(base, ratio=[9, 16],
                         response=json.dumps({'crop_center': [x, 500]}, separators=(',', ':')))
            # Arm B: transposed view; transposed y == original x.
            row_b = dict(base, ratio=[16, 9], transpose=True,
                         response=json.dumps({'crop_center': [500, x]}, separators=(',', ':')))
            all_rows[split]['a'].append(row_a)
            all_rows[split]['b'].append(row_b)

    key = lambda r: (int(r['group'].replace('video', '')), r['frame_id'])
    manifest = {'split_seed': SPLIT_SEED, 'frames_per_video': FRAMES,
                'train_videos': len(train_v), 'dev_videos': len(dev_v),
                'legacy_videos_in_train': legacy,
                'dev_videos': dev_v, 'train_videos_list': train_v,
                'num_scenes': {v: rows[v]['num_scenes'] for v in rows},
                'video_sha256': video_sha, 'rows': {}, 'images_sha256': {}}
    for split in ('train', 'dev'):
        for arm in ('a', 'b'):
            rs = sorted(all_rows[split][arm], key=key)
            for r in rs:
                manifest['images_sha256'][r['image']] = r['image_sha256']
            p = OUT / f'{split}_{arm}.json'
            p.write_text(json.dumps(rs, indent=1), encoding='utf-8')
            manifest['rows'][f'{split}_{arm}'] = dict(count=len(rs), sha256=sha(p))
            print(split, arm, len(rs))
    mp = OUT / 'build_manifest.json'
    mp.write_text(json.dumps(manifest), encoding='utf-8')
    print('MANIFEST', sha(mp))

    # consistency check against legacy 222-frame labels
    old = json.loads(LEGACY_TRAIN.read_text())
    new_a = {r['id']: r for r in all_rows['train']['a']}
    match_img = match_resp = mism = 0
    detail = []
    for r in old:
        n = new_a.get(r['id'])
        if n is None:
            detail.append(('MISSING', r['id']))
            continue
        if n['image_sha256'] == r['image_sha256']:
            match_img += 1
        else:
            mism += 1
            detail.append(('IMG_SHA_DIFF', r['id']))
        if n['response'] == r['response']:
            match_resp += 1
        else:
            detail.append(('RESP_DIFF', r['id'], r['response'], n['response']))
    report = dict(total=len(old), image_sha_match=match_img, image_sha_diff=mism,
                  response_match=match_resp, detail=detail[:50])
    (OUT / 'legacy_consistency.json').write_text(json.dumps(report, indent=1))
    print('LEGACY', json.dumps({k: v for k, v in report.items() if k != 'detail'}))


def _decode_job(job):
    video, boxes, split = job
    v, src_sha, frags = decode_video((video, boxes))
    return v, src_sha, split, frags


if __name__ == '__main__':
    main()
