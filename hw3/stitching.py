import os
import random
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Helpers
def display_color(x, normalized=False):
    plt.figure(figsize=(10, 10))
    if not normalized:
        plt.imshow(x, vmin=0, vmax=1)
    else:
        plt.imshow(x / x.max(), vmin=0, vmax=1)
    return plt

def plot_correspondences(image1, image2, correspondences, color):
    image = np.concatenate((image1, image2), axis=1)
    for correspondence in correspondences:
        point1, point2 = correspondence
        point1 = (int(round(point1[0])), int(round(point1[1])))
        point2 = (int(round(point2[0])), int(round(point2[1])))
        cv2.circle(image, point1, 10, color, 2, cv2.LINE_AA)
        cv2.circle(image, tuple([point2[0] + image1.shape[1], point2[1]]),
                   10, color, 2, cv2.LINE_AA)
        cv2.line(image, point1,
                 tuple([point2[0] + image1.shape[1], point2[1]]), color, 2)
    return display_color(image)

# Q3.1 - SIFT keypoints and descriptors
def run_sift(image, num_features):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=num_features)
    kp, des = sift.detectAndCompute(gray, None)
    return kp, des


# Q3.2 - Initial correspondences via Lowe ratio test
def find_sift_correspondences(kp1, des1, kp2, des2, ratio):
    des1 = des1.astype(float)
    des2 = des2.astype(float)
    # Pairwise Euclidean distances: (a-b)^2 = a^2 - 2ab + b^2  →  (N, M)
    d1_sq = np.sum(des1 ** 2, axis=1)[:, None]
    d2_sq = np.sum(des2 ** 2, axis=1)[None, :]
    dists = np.sqrt(np.maximum(d1_sq + d2_sq - 2 * (des1 @ des2.T), 0))

    nearest_idx = np.argmin(dists, axis=1)
    d_nearest = dists[np.arange(len(kp1)), nearest_idx]
    dists_copy = dists.copy()
    dists_copy[np.arange(len(kp1)), nearest_idx] = np.inf
    d_second = np.min(dists_copy, axis=1)

    correspondences = []
    for i in range(len(kp1)):
        if d_nearest[i] < ratio * d_second[i]:
            correspondences.append((kp1[i].pt, kp2[nearest_idx[i]].pt))
    return correspondences

# Q3.4 - Homography via DLT
def compute_homography(correspondences):
    A = []
    for (p1, p2) in correspondences:
        x,  y  = float(p1[0]), float(p1[1])
        xp, yp = float(p2[0]), float(p2[1])
        A.append([-x, -y, -1,  0,  0,  0, xp*x, xp*y, xp])
        A.append([ 0,  0,  0, -x, -y, -1, yp*x, yp*y, yp])
    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H

# Q3.5 - Apply homography to a set of 2D points
def apply_homography(points, homography):
    pts = np.array(points, dtype=float)               # (N, 2)
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])  # (N, 3)
    warped_h = (homography @ pts_h.T).T               # (N, 3)
    warped = warped_h[:, :2] / warped_h[:, 2:3]       # (N, 2)
    return warped

# Q3.6 - Inlier / outlier split given a homography and threshold
def compute_inliers(homography, correspondences, threshold):
    pts1 = np.array([list(c[0]) for c in correspondences], dtype=float)
    pts2 = np.array([list(c[1]) for c in correspondences], dtype=float)
    warped = apply_homography(pts1, homography)
    dists = np.linalg.norm(warped - pts2, axis=1)
    inliers  = [c for c, d in zip(correspondences, dists) if d < threshold]
    outliers = [c for c, d in zip(correspondences, dists) if d >= threshold]
    return inliers, outliers

# Q3.7 - RANSAC
def ransac(correspondences, num_iterations, num_sampled_points, threshold):
    best_H, best_inliers, best_outliers = None, [], correspondences
    for _ in range(num_iterations):
        sample = random.sample(correspondences, num_sampled_points)
        H = compute_homography(sample)
        inliers, outliers = compute_inliers(H, correspondences, threshold)
        if len(inliers) > len(best_inliers):
            best_H, best_inliers, best_outliers = H, inliers, outliers
    return best_H, best_inliers, best_outliers

# Q3.9 - Bilinear interpolation
def interpolate(image, loc):
    x, y = loc[0], loc[1]
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    dx = x - x0
    dy = y - y0
    h, w = image.shape[:2]
    x0c = np.clip(x0,     0, w - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y0c = np.clip(y0,     0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    val = (image[y0c, x0c].astype(float) * (1 - dx) * (1 - dy) +
           image[y0c, x1c].astype(float) *      dx  * (1 - dy) +
           image[y1c, x0c].astype(float) * (1 - dx) *      dy  +
           image[y1c, x1c].astype(float) *      dx  *      dy)
    return val

# Q3.10 - Stitch two images given a homography (vectorised inverse warp)
def stitch_image_given_H(image1, image2, homography):
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]
    out_h, out_w = h1, w1 + w2

    cols, rows = np.meshgrid(np.arange(out_w), np.arange(out_h))
    cols_f, rows_f = cols.ravel(), rows.ravel()
    pts = np.stack([cols_f, rows_f, np.ones(out_h * out_w)])  # (3, N)

    pts2 = homography @ pts
    x2 = pts2[0] / pts2[2]
    y2 = pts2[1] / pts2[2]

    in_img1 = (cols_f < w1) & (rows_f < h1)
    in_img2 = (x2 >= 0) & (x2 <= w2 - 1) & (y2 >= 0) & (y2 <= h2 - 1)

    output = np.zeros((out_h, out_w, image1.shape[2]), dtype=float)

    if np.any(in_img2):
        x2v, y2v = x2[in_img2], y2[in_img2]
        x0 = np.clip(np.floor(x2v).astype(int), 0, w2 - 1)
        y0 = np.clip(np.floor(y2v).astype(int), 0, h2 - 1)
        x1_ = np.clip(x0 + 1, 0, w2 - 1)
        y1_ = np.clip(y0 + 1, 0, h2 - 1)
        dx = (x2v - np.floor(x2v))[:, None]
        dy = (y2v - np.floor(y2v))[:, None]
        val2 = (image2[y0, x0]  * (1 - dx) * (1 - dy) +
                image2[y0, x1_] *      dx  * (1 - dy) +
                image2[y1_, x0] * (1 - dx) *      dy  +
                image2[y1_, x1_]*      dx  *      dy)
        output[rows_f[in_img2], cols_f[in_img2]] = val2

    only1 = in_img1 & ~in_img2
    output[rows_f[only1], cols_f[only1]] = image1[rows_f[only1], cols_f[only1]].astype(float)

    both = in_img1 & in_img2
    output[rows_f[both], cols_f[both]] = (
        output[rows_f[both], cols_f[both]] +
        image1[rows_f[both], cols_f[both]].astype(float)
    ) / 2

    return output.astype(np.uint8)

# Q3.11 - Full pipeline
def stitch_image(image1, image2, num_features, sift_ratio, ransac_iter,
                 ransac_sampled_points, inlier_threshold, use_ransac=True):
    kp1, des1 = run_sift(image1, num_features)
    kp2, des2 = run_sift(image2, num_features)
    correspondences = find_sift_correspondences(kp1, des1, kp2, des2, sift_ratio)

    if use_ransac:
        _, inliers, _ = ransac(correspondences, ransac_iter,
                               ransac_sampled_points, inlier_threshold)
        H = compute_homography(inliers)
    else:
        H = compute_homography(correspondences)

    return stitch_image_given_H(image1, image2, H)


# Main - reproduce all Q3 outputs
if __name__ == "__main__":
    os.makedirs("Data/Solutions", exist_ok=True)

    image1 = np.asarray(Image.open("Data/Problem_3/uttower_left.jpg"))
    image2 = np.asarray(Image.open("Data/Problem_3/uttower_right.jpg"))

    # Q3.3 - initial correspondences
    kp1, des1 = run_sift(image1, 2000)
    kp2, des2 = run_sift(image2, 2000)
    correspondences = find_sift_correspondences(kp1, des1, kp2, des2, 0.6)
    plot = plot_correspondences(image1, image2, correspondences, (0, 0, 255))
    plot.savefig("Data/Solutions/question_3_3.pdf", format="pdf", bbox_inches="tight")
    plt.close("all")
    print(f"Q3.3: {len(correspondences)} initial correspondences")

    # Q3.8 - RANSAC inliers / outliers
    _, inliers, outliers = ransac(correspondences, 50, 6, 3)
    plot = plot_correspondences(image1, image2, inliers,  (0, 255, 0))
    plot.savefig("Data/Solutions/question_3_8_inliers.pdf",  format="pdf", bbox_inches="tight")
    plt.close("all")
    plot = plot_correspondences(image1, image2, outliers, (255, 0, 0))
    plot.savefig("Data/Solutions/question_3_8_outliers.pdf", format="pdf", bbox_inches="tight")
    plt.close("all")
    print(f"Q3.8: {len(inliers)} inliers, {len(outliers)} outliers")

    # Q3.12 - stitched with RANSAC
    print("Q3.12: stitching with RANSAC …")
    stitched = stitch_image(image1, image2, 2000, 0.6, 50, 6, 3)
    plot = display_color(stitched / 255.0)
    plot.savefig("Data/Solutions/question_3_12.pdf", format="pdf", bbox_inches="tight")
    plt.close("all")

    # Q3.13 - stitched without RANSAC
    print("Q3.13: stitching without RANSAC …")
    stitched_no_ransac = stitch_image(image1, image2, 2000, 0.6, 50, 6, 3, use_ransac=False)
    plot = display_color(stitched_no_ransac / 255.0)
    plot.savefig("Data/Solutions/question_3_13.pdf", format="pdf", bbox_inches="tight")
    plt.close("all")

    print("Done - outputs written to Data/Solutions/")
