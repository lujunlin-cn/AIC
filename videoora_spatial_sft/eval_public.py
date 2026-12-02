"""Recompute public LIVE-YT-VC crop IoU from saved raw model answers.

This evaluator uses original-image geometry directly. It does not read or
approximate competition labels and its output is not an official Score.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    assert area_a > 0 and area_b > 0
    return intersection / (area_a + area_b - intersection)


def original_window(center, W, H, arm):
    if arm == 'a':
        width = min(W, H * 9 / 16)
        height = width * 16 / 9
        left = min(max(center / 1000 * W - width / 2, 0), W - width)
        return [left, 0.0, left + width, height]
    transposed_w, transposed_h = H, W
    width = min(transposed_w, transposed_h * 16 / 9)
    height = width * 9 / 16
    top = min(max(center / 1000 * transposed_h - height / 2, 0),
              transposed_h - height)
    return [top, 0.0, top + height, width]


def evaluate(data_root, raw_path, arm):
    rows = json.loads((data_root / f'dev_{arm}.json').read_text())
    labels = {}
    for row in rows:
        box = row['human_raw_crop_original_pixels']
        labels[(row['group'], row['frame_id'])] = (
            row['original_size'], [box['left'], box['top'], box['right'], box['bottom']])
    raw = json.loads(raw_path.read_text())
    per_condition = {}
    frame_counts = {}
    for condition, videos in raw.items():
        per_video = {}
        count = 0
        for video, frames in videos.items():
            values = []
            for frame in frames:
                key = (video, frame['frame_id'])
                assert key in labels, key
                (W, H), truth = labels[key]
                answer = json.loads(frame['raw'])
                coordinate = answer['crop_center'][0 if arm == 'a' else 1]
                predicted = original_window(coordinate, W, H, arm)
                values.append(iou(predicted, truth))
                count += 1
            per_video[video] = float(np.mean(values))
        per_condition[condition] = per_video
        frame_counts[condition] = count
    summary = {
        condition: {
            'sources': len(values),
            'frames': frame_counts[condition],
            'source_macro_iou': float(np.mean(list(values.values()))),
        }
        for condition, values in per_condition.items()
    }
    return raw, per_condition, summary


def paired_report(per_condition, baseline, candidate, seed=20261023):
    ids = sorted(set(per_condition[baseline]) & set(per_condition[candidate]))
    assert ids and set(per_condition[baseline]) == set(per_condition[candidate])
    delta = np.array([per_condition[candidate][v] - per_condition[baseline][v]
                      for v in ids])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(ids), size=(10000, len(ids)))
    means = delta[indices].mean(axis=1)
    return {
        'baseline': baseline,
        'candidate': candidate,
        'sources': len(ids),
        'mean_delta': float(delta.mean()),
        'ci95': np.percentile(means, [2.5, 97.5]).tolist(),
        'improved_sources': int((delta > 0).sum()),
        'regressed_sources': int((delta < 0).sum()),
        'unchanged_sources': int((delta == 0).sum()),
        'bootstrap_iterations': 10000,
        'bootstrap_seed': seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--arm', choices=['a', 'b'], required=True)
    parser.add_argument('--baseline')
    parser.add_argument('--candidate')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw, per_condition, summary = evaluate(args.data_root, args.raw, args.arm)
    result = {
        'arm': args.arm,
        'geometry': 'original-image maximum-feasible-window IoU',
        'summary': summary,
        'raw_sha256': sha(args.raw),
        'labels_sha256': sha(args.data_root / f'dev_{args.arm}.json'),
        'official_score': None,
    }
    if args.baseline or args.candidate:
        assert args.baseline and args.candidate
        result['paired'] = paired_report(per_condition, args.baseline, args.candidate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
