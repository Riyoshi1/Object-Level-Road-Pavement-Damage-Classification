import csv
import os
from pathlib import Path
import cv2
import numpy as np
from skimage.color import rgb2gray
from skimage.feature import graycomatrix, graycoprops, hog
from tqdm import tqdm
import time

PATH = "FinalDataset_1024"
RES_PATH = "FinalDataset_cropped"
IMG_PATH = os.path.join(PATH, "images")
LBL_PATH = os.path.join(PATH, "labels")
SPLIT = ["train", "val", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LABEL_NAMES = {
    0: "Depression",
    1: "Rutting",
    2: "Upheaval",
    3: "Pothole",
    4: "Patching",
}

CROP_SIZE = (224, 224)
META_COLS = [
    "split",
    "source_image",
    "instance_idx",
    "class_id",
    "class_name",
    "crop_path",
    "too_bright",
    "too_dark",
]

GLCM_LEVELS = 32
GLCM_DISTANCES = (1, 2, 4, 8, 16)
GLCM_ANGLES_DEG = (0.0, 45.0, 90.0, 135.0)
GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation")

SOBEL_KSIZE = 3
SOBEL_SCALE = 0.25  # Downscale image by 0.25x for Sobel feature extraction (56x56 from 224x224)

MAX_BRIGHTNESS = 200
MIN_BRIGHTNESS = 100


def poly2bbox(path, return_center=False, clamp=True):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Invalid path: {path}")

    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    result = []
    for line_num, row in enumerate(lines, start=1):
        stripped = row.strip()
        if not stripped:
            continue

        parts = stripped.split()
        class_id = int(parts[0])
        coords = [float(v) for v in parts[1:]]

        if len(coords) < 6 or len(coords) % 2 != 0:
            raise ValueError(
                f"Invalid polygon coordinates on line {line_num} of '{path}': "
                f"expected an even number of >= 6 values, got {len(coords)}."
            )

        xs = coords[0::2]
        ys = coords[1::2]

        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)

        if clamp:
            x1 = max(0.0, min(1.0, x1))
            x2 = max(0.0, min(1.0, x2))
            y1 = max(0.0, min(1.0, y1))
            y2 = max(0.0, min(1.0, y2))

        if return_center:
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            w = x2 - x1
            h = y2 - y1
            result.append([class_id, cx, cy, w, h])
        else:
            result.append([class_id, x1, y1, x2, y2])

    return result


def extract_base_crop(
    img: np.ndarray,
    size: tuple[int, int],
    xyxy: list[float],
) -> tuple[np.ndarray, bool, bool, bool] | None:
    width_out, height_out = size
    x1, y1, x2, y2 = map(int, xyxy)
    if x2 <= x1 or y2 <= y1:
        return None

    h, w = img.shape[:2]
    if (x2 - x1) * (y2 - y1) < width_out * height_out:
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        half_w = width_out / 2.0
        half_h = height_out / 2.0

        x1 = max(0, int(round(cx - half_w)))
        y1 = max(0, int(round(cy - half_h)))
        x2 = min(w, x1 + width_out)
        y2 = min(h, y1 + height_out)
        x1 = max(0, x2 - width_out)
        y1 = max(0, y2 - height_out)

    crop_img = img[y1:y2, x1:x2]
    if crop_img.size == 0:
        return None

    raw_crop = cv2.resize(crop_img, (width_out, height_out), interpolation=cv2.INTER_LANCZOS4)

    hsv = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2HSV)
    value_channel = hsv[:, :, 2].astype(np.float32)
    half_thresh = value_channel.size * 0.5

    deviate_max = value_channel > MAX_BRIGHTNESS
    deviate_min = value_channel < MIN_BRIGHTNESS

    too_bright = bool(np.sum(deviate_max) >= half_thresh)
    too_dark = bool(np.sum(deviate_min) >= half_thresh)
    needs_adjust = bool(np.sum(deviate_max | deviate_min) >= half_thresh)

    return raw_crop, too_bright, too_dark, needs_adjust


def apply_brightness_limit(raw_crop: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2HSV)
    value_channel = hsv[:, :, 2].astype(np.float32)

    raw_min = float(np.min(value_channel))
    raw_max = float(np.max(value_channel))
    raw_range = raw_max - raw_min

    if raw_range <= 0.0:
        return raw_crop.copy()

    target_range = float(MAX_BRIGHTNESS - MIN_BRIGHTNESS)
    adjusted_v = (value_channel - raw_min) * (target_range / raw_range) + float(MIN_BRIGHTNESS)
    hsv[:, :, 2] = np.clip(np.rint(adjusted_v), 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def save_crop_image(crop_img: np.ndarray, filename: str) -> None:
    out_path = Path(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop_img)


def check_integrity(img_path: str | Path, label_path: str | Path) -> bool:
    img_file = Path(img_path)
    label_file = Path(label_path)

    if not img_file.is_file() or img_file.stat().st_size == 0:
        return False

    if not label_file.is_file() or label_file.stat().st_size == 0:
        return False

    try:
        img = cv2.imread(str(img_file), cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            return False
    except Exception:
        return False

    try:
        content = label_file.read_text(encoding="utf-8")
        if not content.strip():
            return False
    except (OSError, UnicodeDecodeError):
        return False

    return True


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(arr)
    return arr / norm if norm > 0.0 else arr


def extract_hog_features(gray: np.ndarray) -> np.ndarray:
    hog_raw = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return _l2_normalize(hog_raw)


def extract_glcm_features(gray: np.ndarray) -> np.ndarray:
    """Extract L2-normalized multi-scale GLCM features averaged across angles."""
    quantized = np.clip(
        np.floor(np.clip(gray, 0.0, 1.0) * GLCM_LEVELS),
        0,
        GLCM_LEVELS - 1,
    ).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=list(GLCM_DISTANCES),
        angles=[np.deg2rad(a) for a in GLCM_ANGLES_DEG],
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    glcm_angle_mean = glcm.mean(axis=3, keepdims=True)

    glcm_parts = [
        graycoprops(glcm_angle_mean, prop).ravel().astype(np.float64)
        for prop in GLCM_PROPS
    ]
    return _l2_normalize(np.concatenate(glcm_parts))


def extract_sobel_all_pixels(gray: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Downscale gray by SOBEL_SCALE and extract L2-normalized all-pixel Sobel gx, gy, and mag."""
    gray_f32 = np.clip(gray, 0.0, 1.0).astype(np.float32)

    if SOBEL_SCALE != 1.0:
        interp = cv2.INTER_AREA if SOBEL_SCALE < 1.0 else cv2.INTER_LINEAR
        gray_scaled = cv2.resize(gray_f32, (0, 0), fx=SOBEL_SCALE, fy=SOBEL_SCALE, interpolation=interp)
    else:
        gray_scaled = gray_f32

    gx = cv2.Sobel(gray_scaled, cv2.CV_64F, 1, 0, ksize=SOBEL_KSIZE)
    gy = cv2.Sobel(gray_scaled, cv2.CV_64F, 0, 1, ksize=SOBEL_KSIZE)
    mag = np.hypot(gx, gy)

    all_px = np.concatenate([gx.ravel(), gy.ravel(), mag.ravel()])
    return _l2_normalize(all_px), gray_scaled.shape

glcm_total_time = 0
hog_total_time = 0
sobel_total_time = 0
def extract_all_features(bgr_crop: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    global glcm_total_time, hog_total_time, sobel_total_time
    
    rgb_norm = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    gray = rgb2gray(rgb_norm)

    now = time.time()
    hog_vec = extract_hog_features(gray)
    hog_total_time += time.time() - now
    
    now = time.time()
    glcm_vec = extract_glcm_features(gray)
    glcm_total_time += time.time() - now
    
    now = time.time()
    sobel_vec, scaled_shape = extract_sobel_all_pixels(gray)
    sobel_total_time += time.time() - now
    return hog_vec, glcm_vec, sobel_vec, scaled_shape


def build_sobel_pixel_names(map_shape: tuple[int, int]) -> list[str]:
    h, w = map_shape
    names: list[str] = []
    for prefix in ("sobel_gx", "sobel_gy", "sobel_mag"):
        for r in range(h):
            for c in range(w):
                names.append(f"{prefix}_{r}_{c}")
    return names


def write_feature_csv(
    csv_path: str,
    meta_rows: list[dict[str, object]],
    feature_vectors: list[np.ndarray],
    feature_names: list[str],
) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = META_COLS + feature_names
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for meta, vec in zip(meta_rows, feature_vectors):
            row = dict(meta)
            for col_name, val in zip(feature_names, vec):
                row[col_name] = float(val)
            writer.writerow(row)


def main() -> None:
    data_by_cond: dict[str, dict[str, list]] = {
        "raw": {"meta": [], "hog": [], "glcm": [], "sobel": []},
        "brightness_limited": {"meta": [], "hog": [], "glcm": [], "sobel": []},
    }
    global hog_total_time, glcm_total_time, sobel_total_time
    img_count = 0
    sobel_map_shape: tuple[int, int] | None = None

    for split in SPLIT:
        split_img_dir = Path(IMG_PATH) / split
        split_lbl_dir = Path(LBL_PATH) / split

        img_files = [
            p for p in sorted(split_img_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]

        for img_path in tqdm(img_files, desc=f"Processing {split}..."):
            lbl_path = split_lbl_dir / f"{img_path.stem}.txt"

            if not check_integrity(str(img_path), str(lbl_path)):
                continue

            img_array = cv2.imread(str(img_path))
            if img_array is None:
                continue

            h, w = img_array.shape[:2]
            lbl_data = poly2bbox(str(lbl_path))

            for i, row_data in enumerate(lbl_data):
                cls_id, x1, y1, x2, y2 = row_data
                if cls_id not in LABEL_NAMES:
                    continue

                box_px = [x1 * w, y1 * h, x2 * w, y2 * h]
                base_crop = extract_base_crop(img_array, CROP_SIZE, box_px)
                if base_crop is None:
                    continue

                img_count += 1
                raw_crop, too_bright, too_dark, needs_adjust = base_crop
                crop_filename = f"{img_path.stem}_{i}{img_path.suffix}"
                class_folder = LABEL_NAMES[cls_id]

                raw_crop_path = os.path.join(RES_PATH, "raw", split, class_folder, crop_filename)
                save_crop_image(raw_crop, raw_crop_path)

                raw_hog, raw_glcm, raw_sobel, scaled_shape = extract_all_features(raw_crop)
                if sobel_map_shape is None:
                    sobel_map_shape = scaled_shape

                base_meta = {
                    "split": split,
                    "source_image": img_path.name,
                    "instance_idx": i,
                    "class_id": cls_id,
                    "class_name": class_folder,
                    "too_bright": too_bright,
                    "too_dark": too_dark,
                }

                data_by_cond["raw"]["meta"].append({**base_meta, "crop_path": raw_crop_path})
                data_by_cond["raw"]["hog"].append(raw_hog)
                data_by_cond["raw"]["glcm"].append(raw_glcm)
                data_by_cond["raw"]["sobel"].append(raw_sobel)

                lim_crop_path = os.path.join(
                    RES_PATH, "brightness_limited", split, class_folder, crop_filename
                )
                if needs_adjust:
                    lim_crop = apply_brightness_limit(raw_crop)
                    save_crop_image(lim_crop, lim_crop_path)
                    lim_hog, lim_glcm, lim_sobel, _ = extract_all_features(lim_crop)
                else:
                    save_crop_image(raw_crop, lim_crop_path)
                    lim_hog, lim_glcm, lim_sobel = raw_hog, raw_glcm, raw_sobel

                data_by_cond["brightness_limited"]["meta"].append(
                    {**base_meta, "crop_path": lim_crop_path}
                )
                data_by_cond["brightness_limited"]["hog"].append(lim_hog)
                data_by_cond["brightness_limited"]["glcm"].append(lim_glcm)
                data_by_cond["brightness_limited"]["sobel"].append(lim_sobel)

    os.makedirs(RES_PATH, exist_ok=True)
    has_rows = any(len(bucket["meta"]) > 0 for bucket in data_by_cond.values())
    
    time_csv = os.path.join("feature_extraction", f"time_complexity.csv")
    with open(time_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["feat_extract_algorithm", "mean_elapsed_s"])
        writer.writeheader()
        for alg, total_t in [
            ("HOG", hog_total_time),
            ("GLCM", glcm_total_time),
            ("Sobel", sobel_total_time),
        ]:
            writer.writerow({
                "feat_extract_algorithm": alg,
                "mean_elapsed_s": float(total_t / img_count),
            })
    
    if has_rows and sobel_map_shape is not None:
        glcm_cols = [
            f"glcm_{prop}_d{dist}"
            for prop in GLCM_PROPS
            for dist in GLCM_DISTANCES
        ]
        sobel_cols = build_sobel_pixel_names(sobel_map_shape)

        for cond_name, bucket in data_by_cond.items():
            if not bucket["meta"]:
                continue

            hog_cols = [f"hog_{i}" for i in range(len(bucket["hog"][0]))]
            hog_csv = os.path.join(RES_PATH, f"features_hog_{cond_name}.csv")
            glcm_csv = os.path.join(RES_PATH, f"features_glcm_{cond_name}.csv")
            sobel_csv = os.path.join(RES_PATH, f"features_sobel_{cond_name}.csv")

            write_feature_csv(hog_csv, bucket["meta"], bucket["hog"], hog_cols)
            write_feature_csv(glcm_csv, bucket["meta"], bucket["glcm"], glcm_cols)
            write_feature_csv(sobel_csv, bucket["meta"], bucket["sobel"], sobel_cols)

            print(
                f"[{cond_name}] Saved {len(bucket['meta'])} rows across:\n"
                f"  - {hog_csv}\n"
                f"  - {glcm_csv} ({len(glcm_cols)} multi-scale GLCM features)\n"
                f"  - {sobel_csv} ({len(sobel_cols)} Sobel pixel features at {SOBEL_SCALE}x scale)"
            )
    else:
        print("No valid crops or features extracted; CSV files not written.")


if __name__ == "__main__":
    main()