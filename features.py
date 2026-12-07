from pathlib import Path
import pandas as pd
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

image_dir = Path("processed_train_images")
data = pd.read_csv("splits.csv")

missing = 0

for id_code in data["id_code"]:
    path = image_dir / (id_code + ".png")

    if not path.is_file():
        missing += 1

if missing > 0:
    raise ValueError("Some images are missing")

def create_mask(img, margin=0):
    height, width = img.shape[:2]

    mask = np.zeros((height, width), dtype=np.uint8)

    radius = int(width * 0.48) - margin

    cv2.circle(mask, (width//2, height//2), radius, 255, -1)

    return mask

def color_features(img):
    features = []

    mask = create_mask(img)

    for channel in range(3):
        hist = cv2.calcHist([img], [channel], mask, [32], [0, 256])
        hist = hist.flatten()
        hist = hist / hist.sum()

        features.extend(hist)

    return np.array(features)

def hog_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))

    features = hog(gray,
                   orientations=9,
                   pixels_per_cell=(16, 16),
                   cells_per_block=(2, 2))

    return features

def lbp_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    lbp = local_binary_pattern(gray, 8, 1, method="uniform")

    mask = create_mask(img, margin=1)

    hist, bin_edges = np.histogram(lbp[mask > 0], bins=10, range=(0, 10))
    hist = hist / hist.sum()

    return hist

all_features = []

for id_code in data["id_code"]:
    path = image_dir / (id_code + ".png")
    img = cv2.imread(str(path))

    if img is None:
        raise ValueError(f"Cannot read image: {id_code}")

    color = color_features(img)
    hog_vector = hog_features(img)
    lbp_vector = lbp_features(img)

    combined = np.concatenate([color, hog_vector, lbp_vector])

    all_features.append(combined)
    if len(all_features) % 100 == 0:
        print("Images processed:", len(all_features))

X = np.array(all_features)

print("Feature matrix shape:", X.shape)

np.save("features.npy", X)
print("Features saved successfully")
