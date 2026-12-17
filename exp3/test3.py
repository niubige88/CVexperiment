# -*- coding: utf-8 -*-
"""实验三：图像关键点检测及图像拼接
运行环境：conda 环境 cvexp。
功能：SIFT 特征检测 -> FLANN 匹配 -> Lowe 比率测试 -> RANSAC 单应性估计 -> 透视变换拼接，
并额外完成图像尺寸不匹配与亮度差异两种不规则条件下的拼接对比实验。
"""
import os
import json
import cv2
import numpy as np

IMG_DIR = '.'
OUT_DIR = 'images'
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 工具函数 ----------
def sift_match(gray_a, gray_b, ratio=0.7, trees=5, checks=50):
    """提取 SIFT 特征并用 FLANN + Lowe's ratio test 完成匹配。"""
    sift = cv2.SIFT_create()
    kp_a, des_a = sift.detectAndCompute(gray_a, None)
    kp_b, des_b = sift.detectAndCompute(gray_b, None)

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=trees)
    search_params = dict(checks=checks)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des_a, des_b, k=2)

    good_matches = []
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good_matches.append(m)
    return kp_a, kp_b, des_a, des_b, matches, good_matches


def estimate_homography(kp_a, kp_b, good_matches, ransac_thresh=5.0):
    """由匹配点估计从 B 到 A 的单应矩阵。"""
    src_pts = np.float32([kp_b[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_a[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
    inliers = int(mask.sum()) if mask is not None else 0
    return H, mask, inliers


def warp_and_stitch(img_a, img_b, H, white_border=False):
    """将 B 变换到 A 的坐标系并拼接，返回结果及变换后 B 的四角坐标。"""
    h_a, w_a = img_a.shape[:2]
    h_b, w_b = img_b.shape[:2]
    pts = np.float32([[0, 0], [0, h_b], [w_b, h_b], [w_b, 0]]).reshape(-1, 1, 2)
    dst_corners = cv2.perspectiveTransform(pts, H)
    all_corners = np.concatenate(
        [dst_corners,
         np.float32([[0, 0], [w_a, 0], [w_a, h_a], [0, h_a]]).reshape(-1, 1, 2)],
        axis=0)
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)
    translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float32)
    warped = cv2.warpPerspective(img_b, translation @ H, (x_max - x_min, y_max - y_min))
    if white_border:
        warped[:] = np.where(warped.sum(axis=2, keepdims=True) == 0, 255, warped)
    # 将基准图复制到对应位置
    warped[-y_min:h_a - y_min, -x_min:w_a - x_min] = img_a
    return warped, dst_corners, (x_min, y_min, x_max, y_max)


def do_pipeline(img_a, img_b, tag, ratio=0.7, save_match=True):
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    kp_a, kp_b, des_a, des_b, matches, good = sift_match(gray_a, gray_b, ratio=ratio)
    H, mask, inliers = estimate_homography(kp_a, kp_b, good)
    stitched, corners, box = warp_and_stitch(img_a, img_b, H)
    stats = {
        'tag': tag,
        'a_size': list(img_a.shape[:2][::-1]),
        'b_size': list(img_b.shape[:2][::-1]),
        'kp_a': len(kp_a),
        'kp_b': len(kp_b),
        'initial_matches': len(matches),
        'good_matches': len(good),
        'ratio': round(len(good) / max(len(matches), 1), 4),
        'ransac_inliers': inliers,
        'inlier_ratio': round(inliers / max(len(good), 1), 4),
        'stitched_size': list(stitched.shape[:2][::-1]),
    }
    print(f'--- {tag} ---')
    for k, v in stats.items():
        print(f'{k}: {v}')
    if save_match:
        vis = cv2.drawMatches(img_a, kp_a, img_b, kp_b, good, None,
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(os.path.join(OUT_DIR, f'match_{tag}.jpg'), vis)
    cv2.imwrite(os.path.join(OUT_DIR, f'stitched_{tag}.jpg'), stitched)
    return stats, stitched


def main():
    img_a = cv2.imread(os.path.join(IMG_DIR, 'a.jpg'))
    img_b = cv2.imread(os.path.join(IMG_DIR, 'b.jpg'))
    if img_a is None or img_b is None:
        raise FileNotFoundError('未找到 a.jpg 或 b.jpg')

    results = []
    # 1. 正常拼接
    stats, _ = do_pipeline(img_a, img_b, 'normal')
    results.append(stats)

    # 2. 尺寸不匹配：把 B 缩小到 0.6 倍后再拼接
    img_b_small = cv2.resize(img_b, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    stats, _ = do_pipeline(img_a, img_b_small, 'size_mismatch', save_match=False)
    results.append(stats)

    # 3. 尺寸修复：把缩小后的 B 再放大到接近 A 的尺度
    img_b_restored = cv2.resize(img_b_small, (img_b.shape[1], img_b.shape[0]),
                                interpolation=cv2.INTER_LINEAR)
    stats, _ = do_pipeline(img_a, img_b_restored, 'size_restored', save_match=False)
    results.append(stats)

    # 4. 亮度差异：把 A 提亮（模拟不同光照条件）
    img_a_bright = cv2.convertScaleAbs(img_a, alpha=1.35, beta=35)
    stats, _ = do_pipeline(img_a_bright, img_b, 'brightness', save_match=False)
    results.append(stats)

    with open(os.path.join(OUT_DIR, 'stitch_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print('全部实验完成，结果保存至 images/ 目录。')


if __name__ == '__main__':
    main()
