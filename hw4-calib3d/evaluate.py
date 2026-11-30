"""Иллюстрации и дополнительные эксперименты для отчёта HW4."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from calib3d import calibrate, detect_board, disparity_metrics, read_image, sgbm, stereo_depth


DATA = Path('data')
OUT = Path('out')
SQUARE_M = 0.126 / 6
CONFIGS = [(16, 5), (32, 3), (32, 5), (64, 7)]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def calibration_figures():
    camera = read_json(OUT / 'camera-clean.json')
    names = camera['image_names']
    kept = dict(zip(camera['kept_indices'], camera['per_image_after_px']))
    with (OUT / 'per-image.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image', 'rms_before_px', 'rms_after_px'])
        for i, (name, error) in enumerate(zip(names, camera['per_image_before_px'])):
            writer.writerow([name, error, kept.get(i, '')])

    objects, images, size, names = detect_board(DATA / 'boards', 7, 5, SQUARE_M)
    subset = [i for i, name in enumerate(names) if int(Path(name).stem) % 2 == 0]
    rms, K, distortion, *_ = calibrate([objects[i] for i in subset],
                                       [images[i] for i in subset], size)
    write_json(OUT / 'camera-subset.json', dict(
        image_names=[names[i] for i in subset], rms_px=rms, K=K.tolist(),
        distortion=distortion.ravel().tolist()))

    original = read_image(DATA / 'boards' / '13.jpg')
    panels = [original.copy()]
    for k, d in [('K_before', 'distortion_before'), ('K', 'distortion')]:
        K = np.float64(camera[k])
        panels.append(cv2.undistort(original, K, np.float64(camera[d])))
    labels = ['Input', 'All 20 poses', 'After rejection (19)']
    for panel, label in zip(panels, labels):
        cv2.putText(panel, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(panel, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(OUT / 'undistort.jpg'), np.hstack(panels))


def measurement_figures():
    pose = read_json(OUT / 'pose.json')
    annotation = read_json(DATA / 'measurement-points.json')
    write_json(OUT / 'measure-spec.json', dict(
        pose, pixels=annotation['pixels'], truth_length_m=annotation['truth_length_m']))

    rvec, tvec = np.float64(pose['rvec']), np.float64(pose['tvec_m'])
    rotation, _ = cv2.Rodrigues(rvec)
    # Детектор ставит начало во внутренний правый нижний угол.
    outer = np.float64([-SQUARE_M, -SQUARE_M, 0])
    offset = SQUARE_M * np.float64(annotation['projection_from_outer_bottom_right_cells'])
    normal_truth = annotation['screen_normal_distance_m']
    origin_truth = float(np.linalg.norm(np.r_[outer[:2] + offset, normal_truth]))
    outer_truth = float(np.linalg.norm(np.r_[offset, normal_truth]))
    write_json(OUT / 'screen-distances.json', dict(
        reference_normal_m=normal_truth, estimated_normal_m=float(abs((rotation.T @ tvec)[2])),
        reference_internal_origin_m=origin_truth, estimated_internal_origin_m=float(np.linalg.norm(tvec)),
        reference_outer_corner_m=outer_truth, estimated_outer_corner_m=float(np.linalg.norm(rotation @ outer + tvec)),
        optical_axis_z_m=float(tvec[2])))

    frame = read_image(DATA / 'measurement.jpg')
    corners, _ = cv2.projectPoints(np.float64([[0, 0, 0], outer]), rvec, tvec,
                                   np.float64(pose['K']), np.float64(pose['distortion']))
    a, b = map(tuple, annotation['pixels'])
    cv2.line(frame, a, b, (0, 170, 255), 3, cv2.LINE_AA)
    for point in (a, b):
        cv2.circle(frame, point, 6, (0, 170, 255), -1, cv2.LINE_AA)
    for point, label, color in zip(corners.reshape(2, 2).round().astype(int),
                                   ['O', 'C'], [(0, 255, 0), (255, 120, 30)]):
        u, v = point
        cv2.circle(frame, (u, v), 7, color, -1, cv2.LINE_AA)
        cv2.putText(frame, label, (u + 10, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.imwrite(str(OUT / 'measurement-marked.jpg'), frame)


def stereo_figures():
    rows, alignment = [], {}
    for case in ('case1', 'case2', 'case3'):
        folder, destination = Path('sample_data') / case, OUT / case
        left, right = read_image(folder / 'left.png'), read_image(folder / 'right.png')
        gray_l, gray_r = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right))
        alignment[case] = []
        for u, v in [(82, 22), (142, 45), (201, 69)]:
            patch = gray_l[v-5:v+6, u-5:u+6]
            search = gray_r[v-8:v+9, u-37:u+6]
            scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            _, correlation, _, (x, y) = cv2.minMaxLoc(scores)
            alignment[case].append(dict(u=u, v=v, disparity_px=32-x, row_delta_px=y-3,
                                        correlation=correlation))

        with np.load(folder / 'gt.npz', allow_pickle=False) as data:
            truth, valid = data['disparity'], data['valid']
            focal, baseline, doffs = float(data['K'][0, 0]), float(data['baseline_m']), float(data['doffs'])
        output = np.load(destination / 'result.npz', allow_pickle=False)
        for n, b in CONFIGS:
            disparity = output['disparity'] if (n, b) == (32, 5) else sgbm(left, right, n, b)
            row = dict(case=case, num_disparities=n, block_size=b, P1=8*b*b, P2=32*b*b)
            rows.append(dict(row, **disparity_metrics(disparity, truth, valid)))

        depth = output['depth_m']
        truth_depth = stereo_depth(truth, focal, baseline, doffs)
        roi = np.s_[10:85, 80:220]
        gt = valid[roi]
        paired = gt & np.isfinite(depth[roi])
        write_json(destination / 'depth-metrics.json', dict(
            roi_xyxy=[80, 10, 220, 85], gt_pixels=int(gt.sum()),
            coverage_pct=100 * int(paired.sum()) / int(gt.sum()),
            median_truth_m=float(np.median(truth_depth[roi][gt])),
            median_prediction_m=float(np.median(depth[roi][paired])),
            mae_m=float(np.mean(np.abs(depth[roi][paired] - truth_depth[roi][paired])))))

        for name, values, maximum in [('disparity', output['disparity'], 16), ('depth', depth, 10)]:
            mask = np.isfinite(values)
            scaled = (np.where(mask, values, 0).clip(0, maximum) * (255 / maximum)).astype(np.uint8)
            colored = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
            colored[~mask] = 0
            cv2.imwrite(str(destination / f'{name}.png'), colored)
        cv2.imwrite(str(destination / 'valid.png'), np.isfinite(depth).astype(np.uint8) * 255)
        output.close()

    with (OUT / 'stereo-comparison.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUT / 'rectification-check.json', alignment)
    fb, delta = 520 * 0.12, 0.5
    write_json(OUT / 'depth-sensitivity.json', [
        dict(depth_m=z, disparity_px=fb/z, delta_disparity_px=delta,
             linear_delta_m=z*z*delta/fb, exact_delta_m=z-fb/(fb/z+delta))
        for z in (2, 5, 8, 12)
    ])


if __name__ == '__main__':
    calibration_figures()
    measurement_figures()
    stereo_figures()
