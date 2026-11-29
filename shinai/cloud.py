"""Dense stereo point cloud (semi-global block matching) for visualisation, e.g. RViz.

The pair is rectified, shrunk by `scale` (default 1/4: 400x300 per eye at 1600x1200), matched with
cv2.StereoSGBM, and reprojected with the rectification Q matrix (Q scaled for the smaller images:
its cx, cy, f and (cx - cx') / Tx entries scale with the image, so x, y, d in small pixels give the
same 3D point). Points come back in camera-1 coordinates (x = R1^T x_rect), metres, with colours.
"""
import cv2
import numpy as np


class DenseCloud:
    def __init__(self, cal, scale=0.25, num_disp=64, block=5, max_points=60000, z_range=(0.15, 4.0)):
        if not cal.stereo:
            raise ValueError('dense cloud needs a stereo calibration')
        self.cal, self.scale, self.max_points, self.z_range = cal, scale, max_points, z_range
        size = tuple(cal.size[0])
        self.maps = [cv2.initUndistortRectifyMap(cal.K[e], cal.D[e], R, P, size, cv2.CV_16SC2)
                     for e, R, P in ((0, cal.R1, cal.P1), (1, cal.R2, cal.P2))]
        _, _, _, _, Q, _, _ = cv2.stereoRectify(cal.K[0], cal.D[0], cal.K[1], cal.D[1], size, cal.R, cal.T.reshape(3, 1), alpha=0)
        Q = Q.copy()
        Q[0, 3] *= scale
        Q[1, 3] *= scale
        Q[2, 3] *= scale
        Q[3, 3] *= scale
        self.Q = Q
        self.sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block,
                                          P1=8 * 3 * block ** 2, P2=32 * 3 * block ** 2, disp12MaxDiff=1,
                                          uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                                          mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.R1t = np.asarray(cal.R1).T

    def compute(self, left, right):
        """-> (N x 3 float32 points in camera-1 frame, N x 3 uint8 RGB)"""
        rl = cv2.remap(left, *self.maps[0], cv2.INTER_LINEAR)
        rr = cv2.remap(right, *self.maps[1], cv2.INTER_LINEAR)
        s = self.scale
        sl = cv2.resize(rl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        sr = cv2.resize(rr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        disp = self.sgbm.compute(cv2.cvtColor(sl, cv2.COLOR_BGR2GRAY), cv2.cvtColor(sr, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 16.0
        pts = cv2.reprojectImageTo3D(disp, self.Q)
        ok = (disp > 0.5) & np.isfinite(pts[..., 2]) & (pts[..., 2] > self.z_range[0]) & (pts[..., 2] < self.z_range[1])
        P = pts[ok]
        C = sl[ok][:, ::-1]                                  # BGR -> RGB
        if len(P) > self.max_points:
            k = np.random.default_rng(0).choice(len(P), self.max_points, replace=False)
            P, C = P[k], C[k]
        return (P @ self.R1t.T).astype(np.float32), C.astype(np.uint8)
