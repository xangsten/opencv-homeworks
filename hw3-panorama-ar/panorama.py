# -*- coding: utf-8 -*-
"""ДЗ: шаблон. Заполните TODO; команды и контракт — в README.md."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    # центроид, масштаб, матрица T, преобразованные точки
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Ожидаются конечные точки Nx2')
    center = points.mean(axis=0)
    centered = points - center
    mean_distance = np.linalg.norm(centered, axis=1).mean()
    if mean_distance == 0:
        raise ValueError('Все точки совпадают')
    scale = np.sqrt(2) / mean_distance
    T = np.array([[scale, 0, -scale * center[0]],
                  [0, scale, -scale * center[1]],
                  [0, 0, 1]])
    return scale * centered, T


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    # A, SVD, денормализация; проверить ранг
    src, T_src = normalize_points(src)
    dst, T_dst = normalize_points(dst)
    if src.shape != dst.shape or len(src) < 4:
        raise ValueError('Для DLT нужно не менее четырёх пар')

    A = np.zeros((2 * len(src), 9))
    src_h = np.column_stack((src, np.ones(len(src))))
    A[::2, :3] = src_h
    A[1::2, 3:6] = src_h
    A[::2, 6:] = -dst[:, :1] * src_h
    A[1::2, 6:] = -dst[:, 1:] * src_h
    # Для 8×9 последний правый сингулярный вектор есть только в полном SVD.
    _, singular, Vt = np.linalg.svd(A, full_matrices=len(A) < 9)
    if singular[7] <= singular[0] * max(A.shape) * np.finfo(float).eps:
        raise ValueError('Вырожденные соответствия')
    H_norm = Vt[-1].reshape(3, 3)
    H = np.linalg.solve(T_dst, H_norm @ T_src)
    if np.linalg.matrix_rank(H_norm) < 3 or abs(H[2, 2]) <= np.finfo(float).eps * np.linalg.norm(H[2]):
        raise ValueError('Вырожденная или ненормируемая гомография')
    return H / H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    # выборка 4, ошибка репроекции, лучшая маска, уточнение
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if (src.ndim != 2 or src.shape[1] != 2 or src.shape != dst.shape
            or len(src) < 4 or not np.isfinite(src).all() or not np.isfinite(dst).all()):
        raise ValueError('Для RANSAC нужно не менее четырёх конечных пар')
    if not np.isfinite(threshold) or threshold <= 0 or iterations < 1:
        raise ValueError('Порог и число итераций должны быть положительными')

    rng = np.random.default_rng(seed)
    best_mask, best_score = None, (0, -np.inf)
    for _ in range(iterations):
        sample = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt(src[sample], dst[sample])
        except ValueError:
            continue
        errors = np.linalg.norm(project(src, H) - dst, axis=1)
        mask = errors <= threshold
        score = (int(mask.sum()), -errors[mask].sum())
        if score > best_score:
            best_mask, best_score = mask, score
        if best_score[0] == len(src):
            break
    if best_score[0] < 4:
        raise ValueError('RANSAC не нашёл согласованную гомографию')

    H = dlt(src[best_mask], dst[best_mask])
    mask = np.linalg.norm(project(src, H) - dst, axis=1) <= threshold
    if mask.sum() < 4:
        raise ValueError('После уточнения осталось меньше четырёх инлаеров')
    return H, mask


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    # детектор, подходящая норма, knnMatch и ratio test
    extractor, matcher = feature_matcher(detector)
    return match_features(extractor.detectAndCompute(image1, None),
                          extractor.detectAndCompute(image2, None), matcher, ratio)


def feature_matcher(detector):
    if detector == 'sift':
        extractor, norm = cv2.SIFT_create(), cv2.NORM_L2
    elif detector == 'orb':
        extractor, norm = cv2.ORB_create(nfeatures=2000), cv2.NORM_HAMMING
    else:
        raise ValueError('Поддерживаются SIFT и ORB')
    return extractor, cv2.BFMatcher(norm)


def match_features(features1, features2, matcher, ratio=0.75):
    keys1, desc1 = features1
    keys2, desc2 = features2
    if desc1 is None or desc2 is None or len(desc2) < 2:
        raise ValueError('Недостаточно дескрипторов для сопоставления')
    pairs = matcher.knnMatch(desc1, desc2, k=2)
    good = [pair[0] for pair in pairs
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
    return (np.array([keys1[m.queryIdx].pt for m in good], dtype=np.float64).reshape(-1, 2),
            np.array([keys2[m.trainIdx].pt for m in good], dtype=np.float64).reshape(-1, 2))


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms):
    """H_i: кадр i → система первого кадра; чёрный цвет не означает пустоту."""
    # общий холст, сдвиг, маски покрытия и взвешенная сумма
    if not images or len(images) != len(transforms):
        raise ValueError('Каждому кадру нужно своё преобразование')

    bounds = []
    for image, H in zip(images, transforms):
        corners = image_corners(image)
        denominators = corners @ H[2, :2] + H[2, 2]
        if denominators.min() <= 0 <= denominators.max():
            raise ValueError('Линия бесконечности пересекает кадр')
        bounds.append(project(corners, H))
    bounds = np.concatenate(bounds)
    if not np.isfinite(bounds).all():
        raise ValueError('Границы холста не конечны')
    left, top = np.floor(bounds.min(axis=0) + 1e-9)
    right, bottom = np.ceil(bounds.max(axis=0) - 1e-9)
    width, height = int(right - left + 1), int(bottom - top + 1)
    if max(width, height) >= 32767 or width * height > 40_000_000:
        raise ValueError('Гомографии дают слишком большой холст')
    shift = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], dtype=np.float64)
    def warps():
        for image, H in zip(images, transforms):
            shifted = shift @ H
            warped = cv2.warpPerspective(image, shifted, (width, height),
                                         borderMode=cv2.BORDER_REPLICATE)
            mask = cv2.warpPerspective(np.ones(image.shape[:2], np.uint8), shifted,
                                       (width, height), flags=cv2.INTER_NEAREST)
            yield warped, mask

    return blend_warps(warps(), width, height), shift


def blend_warps(warps, width, height):
    total = np.zeros((height, width, 3), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    for warped, mask in warps:
        distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        total += warped * distance[..., None]
        weights += distance
    np.divide(total, weights[..., None], out=total, where=weights[..., None] > 0)
    return np.rint(total).clip(0, 255).astype(np.uint8)


def cylindrical_blend(images, transforms, focal_px):
    """Развернуть лучи средней камеры на цилиндр и применить то же feathering."""
    if not np.isfinite(focal_px) or focal_px <= 0:
        raise ValueError('Фокусное расстояние должно быть положительным')
    h, w = images[len(images) // 2].shape[:2]
    K = np.array([[focal_px, 0, (w - 1) / 2], [0, focal_px, (h - 1) / 2], [0, 0, 1]])
    ray_transforms, boundaries = [], []
    for image, H in zip(images, transforms):
        h, w = image.shape[:2]
        u, v = np.arange(w), np.arange(h)
        edge = np.column_stack((np.r_[u, u, np.zeros(h), np.full(h, w - 1)],
                                np.r_[np.zeros(w), np.full(w, h - 1), v, v],
                                np.ones(2 * (w + h))))
        ray_transform = np.linalg.solve(K, H)
        ray_transform *= np.sign(np.linalg.det(ray_transform))
        ray_transforms.append(ray_transform)
        x, y, z = (edge @ ray_transform.T).T
        boundaries.append(focal_px * np.column_stack((np.arctan2(x, z), y / np.hypot(x, z))))

    boundaries = np.concatenate(boundaries)
    if not np.isfinite(boundaries).all() or np.ptp(boundaries[:, 0]) >= np.pi * focal_px:
        raise ValueError('Цилиндрическая проекция требует дугу обзора меньше 180°')
    left, top = np.floor(boundaries.min(axis=0)).astype(int)
    right, bottom = np.ceil(boundaries.max(axis=0)).astype(int)
    width, height = right - left + 1, bottom - top + 1
    if max(width, height) >= 32767 or width * height > 40_000_000:
        raise ValueError('Гомографии дают слишком большой холст')

    theta = np.arange(left, right + 1)[None, :] / focal_px
    y = np.arange(top, bottom + 1)[:, None] / focal_px
    rays = (np.sin(theta), y, np.cos(theta))

    def warps():
        for image, transform in zip(images, ray_transforms):
            inverse = np.linalg.inv(transform)
            u, v, z = [row[0] * rays[0] + row[1] * rays[1] + row[2] * rays[2] for row in inverse]
            # Точки за плоскостью исходной камеры не принадлежат её кадру.
            valid = z > 1e-12
            map_x = np.divide(u, z, out=np.full(z.shape, -1, np.float32), where=valid)
            map_y = np.divide(v, z, out=np.full(z.shape, -1, np.float32), where=valid)
            warped = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mask = cv2.remap(np.ones(image.shape[:2], np.uint8), map_x, map_y, cv2.INTER_NEAREST)
            yield warped, mask

    return blend_warps(warps(), width, height)


def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    # сгладить углы, затем восстановить H своим DLT
    if not 0 <= alpha <= 1:
        raise ValueError('alpha должна быть от 0 до 1')
    if previous is None or alpha == 1:
        return current
    targets = (1 - alpha) * project(corners, previous) + alpha * project(corners, current)
    return dlt(corners, targets)


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    # варп текстуры и отдельной маски, альфа-композитинг
    size = (frame.shape[1], frame.shape[0])
    warped = cv2.warpPerspective(texture, H, size, borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpPerspective(np.ones(texture.shape[:2], np.uint8), H, size,
                               flags=cv2.INTER_NEAREST).astype(bool)
    result = frame.copy()
    result[mask] = np.rint((1 - opacity) * frame[mask] + opacity * warped[mask]).clip(0, 255)
    return result


def stitch(images, detector='sift', ratio=0.75, seed=0, *, center=False, cylindrical_focal=None):
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    if center or cylindrical_focal is not None:
        recenter = np.linalg.inv(transforms[len(images) // 2])
        transforms = [recenter @ H for H in transforms]
    if cylindrical_focal is None:
        panorama, _ = feather_blend(images, transforms)
    else:
        panorama = cylindrical_blend(images, transforms, cylindrical_focal)
    return panorama, reports


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4, display=False,
             *, corners_log=None):
    if not 0 <= alpha <= 1:
        raise ValueError('alpha должна быть от 0 до 1')
    corners = image_corners(reference)
    extractor, matcher = feature_matcher(detector)
    reference_features = extractor.detectAndCompute(reference, None)
    # Текстура масштабируется в размер опорного изображения.
    tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
    min_inlier_area = 0.01 * (reference.shape[1] - 1) * (reference.shape[0] - 1)
    corner_history = []
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Не удалось открыть видео/камеру')
    writer, previous, count, tracked = None, None, 0, 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            try:
                frame_features = extractor.detectAndCompute(frame, None)
                a, b = match_features(reference_features, frame_features, matcher)
                H, inliers = ransac_homography(a, b, iterations=150)
                if inliers.sum() < 8 or inliers.mean() < 0.35:
                    raise ValueError('Слабая поддержка гомографии')
                hull = cv2.convexHull(a[inliers].astype(np.float32))
                if cv2.contourArea(hull) < min_inlier_area:
                    raise ValueError('Инлаеры занимают слишком маленькую область опоры')
                denominators = corners @ H[2, :2] + H[2, 2]
                quad = project(corners, H).astype(np.float32)
                if (denominators.min() <= 0 <= denominators.max()
                        or not np.isfinite(quad).all() or not cv2.isContourConvex(quad)
                        or cv2.contourArea(quad, oriented=True) < 64):
                    raise ValueError('Некорректная проекция углов опоры')
                visible_area, _ = cv2.intersectConvexConvex(quad, image_corners(frame).astype(np.float32))
                if visible_area < 64:
                    raise ValueError('Опора вне кадра')
                previous = smooth_homography(previous, H, corners, alpha)
                frame = overlay(frame, tex, previous)
                tracked += 1
            except ValueError:
                previous = None  # При потере цели старую H не рисуем.
            if corners_log is not None:
                corner_history.append(None if previous is None else project(corners, previous).tolist())
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 15
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = выход', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Видео не содержит кадров')
    if corners_log is not None:
        path = Path(corners_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(corner_history, allow_nan=False), encoding='utf-8')
    return dict(frames=count, tracked=tracked, fps=count / elapsed)


def main():
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--center', action='store_true', help='Холст в системе среднего кадра')
    p.add_argument('--cylindrical-focal', type=float, help='Цилиндрический холст, фокус в пикселях')
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--display', action='store_true')
    p.add_argument('--corners-log', help='JSON: проекции углов по кадрам, null при потере цели')
    args = parser.parse_args()
    if args.command == 'panorama':
        image, report = stitch([read_image(p) for p in args.images], args.detector, seed=args.seed,
                               center=args.center, cylindrical_focal=args.cylindrical_focal)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, alpha=args.alpha, display=args.display, corners_log=args.corners_log)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
