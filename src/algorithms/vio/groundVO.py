"""Ground-plane monocular visual odometry.

Features on the floor in front of the car are tracked between consecutive
frames (Shi-Tomasi + pyramidal KLT) and mapped onto the ground plane with the
calibrated image->ground homography, which gives them metric coordinates in the
vehicle frame (the camera height fixes the scale). The car's planar motion
between the two frames is the rigid transform (rotation + translation, scale 1)
that best maps the current ground points onto the previous ones, found with a
2-point RANSAC and refit on the inliers.

On low-texture ground (too few inliers) it falls back to aligning consecutive
bird's-eye views with cv2.findTransformECC (Euclidean). If that also fails, the
frame yields no measurement and the filter predicts through it.

No messaging here: GroundVO runs the same in threadVIO, in scripts/vioReplay.py
and in the tests.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from src.algorithms.vio.vioConfig import (
    DEFAULT_CONFIG,
    ground_to_image_homography,
    image_to_ground_homography,
)


@dataclass
class VOResult:
    """Motion of the vehicle between the previous and the current frame,
    expressed in the previous vehicle frame."""

    dx: float              # m, forward
    dy: float              # m, left
    dyaw: float            # rad, counter-clockwise
    cov: np.ndarray        # 3x3 covariance of (dx, dy, dyaw)
    dt: float              # s between the two frames
    t: float               # timestamp of the current frame
    inliers: int
    method: str            # "features" or "ecc"


# ================================ RIGID 2D FIT =========================================
def fit_rigid_2d(src, dst):
    """Least-squares rotation + translation (no scale) with dst ~= R @ src + t.
    src, dst: (N, 2) arrays, N >= 2. Returns (theta, t)."""
    srcMean = src.mean(axis=0)
    dstMean = dst.mean(axis=0)
    a = src - srcMean
    b = dst - dstMean
    cross = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    dot = np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])
    theta = float(np.arctan2(cross, dot))
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return theta, dstMean - R @ srcMean


def _apply_rigid(theta, t, pts):
    c, s = np.cos(theta), np.sin(theta)
    return np.column_stack([c * pts[:, 0] - s * pts[:, 1] + t[0], s * pts[:, 0] + c * pts[:, 1] + t[1]])


def ransac_rigid_2d(src, dst, threshold, iterations, rng=None):
    """Robust fit_rigid_2d. Returns (theta, t, inlierMask) or None.
    Hypotheses come from random point pairs, evaluated all at once."""
    n = len(src)
    if n < 2:
        return None
    rng = np.random.default_rng(0) if rng is None else rng
    i = rng.integers(0, n, size=iterations)
    j = rng.integers(0, n - 1, size=iterations)
    j = j + (j >= i)  # j != i

    # closed-form 2-point fit for every hypothesis
    srcMean = (src[i] + src[j]) / 2
    dstMean = (dst[i] + dst[j]) / 2
    a = src[i] - srcMean
    b = dst[i] - dstMean
    theta = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])
    c, s = np.cos(theta), np.sin(theta)
    tx = dstMean[:, 0] - (c * srcMean[:, 0] - s * srcMean[:, 1])
    ty = dstMean[:, 1] - (s * srcMean[:, 0] + c * srcMean[:, 1])

    # residuals of all points under all hypotheses: (iterations, n)
    px = c[:, None] * src[None, :, 0] - s[:, None] * src[None, :, 1] + tx[:, None]
    py = s[:, None] * src[None, :, 0] + c[:, None] * src[None, :, 1] + ty[:, None]
    err2 = (px - dst[None, :, 0]) ** 2 + (py - dst[None, :, 1]) ** 2
    inlierCounts = np.sum(err2 < threshold ** 2, axis=1)
    best = int(np.argmax(inlierCounts))
    inliers = err2[best] < threshold ** 2
    if inliers.sum() < 2:
        return None

    # refit on the inliers, then refresh the inlier set once
    theta, t = fit_rigid_2d(src[inliers], dst[inliers])
    err2 = np.sum((_apply_rigid(theta, t, src) - dst) ** 2, axis=1)
    refreshed = err2 < threshold ** 2
    if refreshed.sum() >= inliers.sum():
        inliers = refreshed
        theta, t = fit_rigid_2d(src[inliers], dst[inliers])
    return theta, t, inliers


def rigid_fit_covariance(src, dst, theta, t, floorSigma=0.002):
    """Approximate 3x3 covariance of (tx, ty, theta) from the fit residuals."""
    residuals = _apply_rigid(theta, t, src) - dst
    n = len(src)
    sigma2 = max(float(np.sum(residuals ** 2)) / max(2 * n - 3, 1), floorSigma ** 2)
    spread = float(np.sum((src - src.mean(axis=0)) ** 2))
    cov = np.zeros((3, 3))
    cov[0, 0] = cov[1, 1] = sigma2 / n
    cov[2, 2] = sigma2 / max(spread, 1e-6)
    return cov


# ================================ GROUND VO ============================================
class GroundVO:
    """Frame-to-frame planar VO. Call process() with every frame in order."""

    def __init__(self, calib, config=None):
        self.cfg = dict(DEFAULT_CONFIG)
        if config:
            self.cfg.update(config)
        self.calib = calib
        self.K = np.asarray(calib["camera_matrix"], dtype=np.float64)
        self.dist = np.asarray(calib["dist_coeffs"], dtype=np.float64)
        self.width, self.height = (int(v) for v in calib["image_size"])
        self.H = image_to_ground_homography(calib)
        self._rng = np.random.default_rng(0)
        self.mask = self._build_roi_mask()
        self._build_bev_maps()
        self.reset()

    def reset(self):
        self.prevGray = None
        self.prevPoints = None   # (N, 1, 2) float32 image points
        self.prevH = self.H
        self.prevBev = None
        self.prevT = None

    # ------------------------------------------------------------------ geometry
    def image_to_ground(self, points, H=None):
        """(N, 2) distorted pixels -> (N, 2) ground points (m, vehicle frame)."""
        H = self.H if H is None else H
        undistorted = cv2.undistortPoints(
            points.reshape(-1, 1, 2).astype(np.float64), self.K, self.dist, P=self.K
        ).reshape(-1, 2)
        homogeneous = np.column_stack([undistorted, np.ones(len(undistorted))]) @ H.T
        w = homogeneous[:, 2:3]
        w = np.where(np.abs(w) < 1e-12, 1e-12, w)
        return homogeneous[:, :2] / w

    def _in_roi(self, ground):
        cfg = self.cfg
        return (
            (ground[:, 0] > self.calib["camera_x"])  # pixels above the horizon map behind the camera
            & (ground[:, 0] >= cfg["ROI_X_MIN"])
            & (ground[:, 0] <= cfg["ROI_X_MAX"])
            & (np.abs(ground[:, 1]) <= cfg["ROI_Y_MAX"])
        )

    def _build_roi_mask(self):
        """uint8 mask of the pixels that see the ground ROI."""
        ys, xs = np.mgrid[0:self.height, 0:self.width]
        pixels = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
        ground = self.image_to_ground(pixels)
        mask = self._in_roi(ground).reshape(self.height, self.width).astype(np.uint8) * 255
        excluded = int(self.cfg["ROI_EXCLUDE_BOTTOM_ROWS"])
        if excluded > 0:
            mask[-excluded:, :] = 0
        return mask

    def _build_bev_maps(self):
        """Remap tables from a bird's-eye grid over the ROI to the camera image.
        BEV pixel (u, v): u grows to the right (-y), v grows backwards (-x)."""
        cfg = self.cfg
        res = cfg["BEV_RESOLUTION"]
        cols = int(round(2 * cfg["ROI_Y_MAX"] / res))
        rows = int(round((cfg["ROI_X_MAX"] - cfg["ROI_X_MIN"]) / res))
        # ground = M @ (u, v, 1)
        self.bevToGround = np.array([
            [0.0, -res, cfg["ROI_X_MAX"]],
            [-res, 0.0, cfg["ROI_Y_MAX"]],
            [0.0, 0.0, 1.0],
        ])
        vs, us = np.mgrid[0:rows, 0:cols]
        bevPixels = np.column_stack([us.ravel(), vs.ravel(), np.ones(us.size)]).astype(np.float64)
        ground = bevPixels @ self.bevToGround.T
        # project the ground points through the full camera model (with distortion)
        G = ground_to_image_homography(self.calib)
        undistorted = np.column_stack([ground[:, :2], np.ones(len(ground))]) @ G.T
        undistorted = undistorted[:, :2] / undistorted[:, 2:3]
        normalized = np.column_stack([undistorted, np.ones(len(undistorted))]) @ np.linalg.inv(self.K).T
        imagePoints, _ = cv2.projectPoints(
            normalized.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist
        )
        imagePoints = imagePoints.reshape(rows, cols, 2).astype(np.float32)
        self.bevMapX = np.ascontiguousarray(imagePoints[:, :, 0])
        self.bevMapY = np.ascontiguousarray(imagePoints[:, :, 1])
        valid = (
            (imagePoints[:, :, 0] >= 0) & (imagePoints[:, :, 0] <= self.width - 1)
            & (imagePoints[:, :, 1] >= 0) & (imagePoints[:, :, 1] <= self.height - 1)
        )
        # erode so the ECC never samples the border of the valid area
        self.bevMask = cv2.erode(valid.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))

    def bird_eye_view(self, gray):
        return cv2.remap(gray, self.bevMapX, self.bevMapY, cv2.INTER_LINEAR, borderValue=0)

    # ------------------------------------------------------------------ main
    def process(self, frame, t, pitchDelta=0.0, rollDelta=0.0, prior=None):
        """Processes one frame (BGR or grey) taken at time t (s).

        pitchDelta/rollDelta: body attitude change (rad) since calibration, from
        the IMU, applied when PITCH_COMPENSATION is on.
        prior: optional (dx, dy, dyaw) guess used to initialise the ECC fallback.
        Returns a VOResult, or None for the first frame and failed frames."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape[:2] != (self.height, self.width):
            raise ValueError(f"frame is {gray.shape[1]}x{gray.shape[0]}, calibration is {self.width}x{self.height}")

        H = self.H
        if self.cfg["PITCH_COMPENSATION"] and (pitchDelta or rollDelta):
            H = image_to_ground_homography(self.calib, pitchDelta, rollDelta)

        result = None
        bev = None
        if self.prevGray is not None and t > self.prevT:
            dt = t - self.prevT
            result, tracked = self._track_features(gray, H, dt, t)
            if result is None and self.cfg["ECC_ENABLED"]:
                bev = self.bird_eye_view(gray)
                result = self._ecc(bev, dt, t, prior)
        else:
            tracked = None

        self._prepare_next(gray, tracked, H, t, bev)
        return result

    # ------------------------------------------------------------------ features
    def _track_features(self, gray, H, dt, t):
        """Returns (VOResult or None, tracked points in the current frame or None)."""
        if self.prevPoints is None or len(self.prevPoints) < 2:
            return None, None
        cfg = self.cfg
        lkParams = dict(
            winSize=(cfg["KLT_WINDOW"], cfg["KLT_WINDOW"]),
            maxLevel=cfg["KLT_LEVELS"],
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        nextPoints, status, _ = cv2.calcOpticalFlowPyrLK(self.prevGray, gray, self.prevPoints, None, **lkParams)
        backPoints, backStatus, _ = cv2.calcOpticalFlowPyrLK(gray, self.prevGray, nextPoints, None, **lkParams)
        fbError = np.linalg.norm((backPoints - self.prevPoints).reshape(-1, 2), axis=1)
        good = (status.ravel() == 1) & (backStatus.ravel() == 1) & (fbError < cfg["FB_MAX_ERROR"])
        if good.sum() < 2:
            return None, None

        prevGround = self.image_to_ground(self.prevPoints.reshape(-1, 2)[good], self.prevH)
        curGround = self.image_to_ground(nextPoints.reshape(-1, 2)[good], H)
        inRoi = self._in_roi(prevGround) & self._in_roi(curGround)
        prevGround, curGround = prevGround[inRoi], curGround[inRoi]
        tracked = nextPoints[good][inRoi]
        if len(curGround) < cfg["MIN_INLIERS"]:
            return None, tracked

        # vehicle motion = transform taking current-frame ground points into the previous frame
        fit = ransac_rigid_2d(curGround, prevGround, cfg["RANSAC_THRESHOLD"], cfg["RANSAC_ITERATIONS"], self._rng)
        if fit is None:
            return None, tracked
        theta, translation, inliers = fit
        nInliers = int(inliers.sum())
        if nInliers < cfg["MIN_INLIERS"] or nInliers < cfg["MIN_INLIER_RATIO"] * len(curGround):
            return None, tracked
        if not self._plausible(translation, theta, dt):
            return None, tracked

        cov = rigid_fit_covariance(curGround[inliers], prevGround[inliers], theta, translation)
        result = VOResult(
            dx=float(translation[0]), dy=float(translation[1]), dyaw=theta,
            cov=cov, dt=dt, t=t, inliers=nInliers, method="features",
        )
        return result, tracked[inliers]

    def _plausible(self, translation, theta, dt):
        return (
            np.hypot(translation[0], translation[1]) <= self.cfg["MAX_SPEED"] * dt
            and abs(theta) <= self.cfg["MAX_YAW_RATE"] * dt
        )

    # ------------------------------------------------------------------ ECC fallback
    def _ecc(self, bev, dt, t, prior):
        cfg = self.cfg
        if self.prevBev is None:
            self.prevBev = self.bird_eye_view(self.prevGray)
        valid = self.bevMask > 0
        if bev[valid].std() < cfg["ECC_MIN_STD"] or self.prevBev[valid].std() < cfg["ECC_MIN_STD"]:
            return None

        M = self.bevToGround
        Minv = np.linalg.inv(M)
        guess = np.eye(3)
        if prior is not None:
            guess = _rigid_matrix(prior[2], prior[0], prior[1])
        warp = (Minv @ guess @ M)[:2].astype(np.float32)
        try:
            # finds warp with prevBev(warp(p)) ~= bev(p): current BEV pixels -> previous BEV pixels
            correlation, warp = cv2.findTransformECC(
                bev, self.prevBev, warp, cv2.MOTION_EUCLIDEAN,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg["ECC_ITERATIONS"], cfg["ECC_EPSILON"]),
                self.bevMask, 1,
            )
        except cv2.error:
            return None
        if correlation < cfg["ECC_MIN_CORRELATION"]:
            return None
        motion = M @ np.vstack([warp, [0.0, 0.0, 1.0]]) @ Minv
        theta = float(np.arctan2(motion[1, 0], motion[0, 0]))
        translation = motion[:2, 2]
        if not self._plausible(translation, theta, dt):
            return None
        cov = np.diag([cfg["ECC_SIGMA_XY"] ** 2, cfg["ECC_SIGMA_XY"] ** 2, cfg["ECC_SIGMA_YAW"] ** 2])
        return VOResult(
            dx=float(translation[0]), dy=float(translation[1]), dyaw=theta,
            cov=cov, dt=dt, t=t, inliers=0, method="ecc",
        )

    # ------------------------------------------------------------------ bookkeeping
    def _prepare_next(self, gray, tracked, H, t, bev):
        cfg = self.cfg
        points = tracked if tracked is not None else np.empty((0, 1, 2), np.float32)
        if len(points) < cfg["MIN_FEATURES"]:
            mask = self.mask.copy()
            for x, y in points.reshape(-1, 2):
                cv2.circle(mask, (int(x), int(y)), cfg["FEATURE_MIN_DISTANCE"], 0, -1)
            fresh = cv2.goodFeaturesToTrack(
                gray, maxCorners=cfg["MAX_FEATURES"] - len(points),
                qualityLevel=cfg["FEATURE_QUALITY"], minDistance=cfg["FEATURE_MIN_DISTANCE"], mask=mask,
            )
            if fresh is not None:
                points = np.concatenate([points, fresh.astype(np.float32)])
        self.prevPoints = points.reshape(-1, 1, 2).astype(np.float32)
        self.prevGray = gray
        self.prevH = H
        self.prevBev = bev
        self.prevT = t


def _rigid_matrix(theta, tx, ty):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]])
