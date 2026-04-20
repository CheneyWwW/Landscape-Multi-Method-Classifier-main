import cv2, numpy as np
from skimage.feature import local_binary_pattern

def extract_lbp_features(images, resize_dim, num_points, radius):
    feats = []
    for img in images:
        if resize_dim:
            img = cv2.resize(img, resize_dim)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lbp = local_binary_pattern(gray, num_points, radius, method='uniform')
        hist, _ = np.histogram(
            lbp.ravel(),
            bins=np.arange(0, num_points + 3),
            range=(0, num_points + 2)
        )
        hist = hist.astype("float32") / (hist.sum() + 1e-7)
        feats.append(hist)
    return np.stack(feats)
