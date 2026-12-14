import cv2
import numpy as np

rng = np.random.RandomState(0)
W, H = 64, 48
base = rng.randint(0, 256, (H, W), dtype=np.uint8)

def shift(img, dx, dy):
    out = np.roll(img, (dy, dx), axis=(0, 1))
    # avoid wrap: fill borders
    out[:max(0,-dy) or None, :] = base[:max(0,-dy) or None, :]
    return out

dx, dy = 3, 2
prev = base
curr = np.zeros((H, W), dtype=np.uint8)
# manual shift: curr[y, x] = prev[y-dy, x-dx]
for y in range(H):
    for x in range(W):
        sy, sx = y - dy, x - dx
        if 0 <= sy < H and 0 <= sx < W:
            curr[y, x] = prev[sy, sx]
        else:
            curr[y, x] = 128

flow = cv2.calcOpticalFlowFarneback(prev, curr, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
fx, fy = flow[..., 0], flow[..., 1]
print("mean fx", fx.mean(), "mean fy", fy.mean())
# try remap with map_x=fx, map_y=fy
w1 = cv2.remap(prev, fx, fy, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
# compare w1 vs curr
print("w1 vs curr mean abs diff:", np.abs(w1.astype(int) - curr.astype(int)).mean())
# try map_x=-fx, map_y=-fy
w2 = cv2.remap(prev, -fx, -fy, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
print("w2 vs curr mean abs diff:", np.abs(w2.astype(int) - curr.astype(int)).mean())
# gray version
prevg = cv2.cvtColor(prev, cv2.COLOR_GRAY2BGR)
currg = cv2.cvtColor(curr, cv2.COLOR_GRAY2BGR)
flowg = cv2.calcOpticalFlowFarneback(prevg, currg, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
print("gray flow mean fx", flowg[...,0].mean(), "fy", flowg[...,1].mean())
