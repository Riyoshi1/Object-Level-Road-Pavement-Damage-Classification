from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, TypeVar

try:
    import spaces  # Must be imported before torch/CUDA initializes on ZeroGPU Spaces
except ImportError:
    spaces = None  # type: ignore[assignment]

import cv2
import gradio as gr
import joblib
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from gradio_image_annotation import image_annotator
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import graycomatrix, graycoprops, hog
from torchvision import models

F = TypeVar("F", bound=Callable[..., Any])

# ---------------- Configuration ----------------
OUT_DIR = Path(os.getenv("OUT_DIR", "ablation_results"))
CLASSES = ["Depression", "Rutting", "Upheaval", "Patching", "Pothole"]
N_CLASSES = len(CLASSES)

IMG_SIZE = 224

GLCM_LEVELS = 32
GLCM_DISTANCES = (1, 2, 4, 8, 16)
GLCM_ANGLES_DEG = (0.0, 45.0, 90.0, 135.0)
GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation")

MLP_HIDDEN = (256, 128)
MLP_DROPOUT = 0.3

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CPU_DEVICE = torch.device("cpu")


def gpu_decorator(fn: F) -> F:
    if spaces is not None and hasattr(spaces, "GPU"):
        return spaces.GPU()(fn)  # type: ignore[return-value]
    return fn


@gpu_decorator
def _run_encoder_gpu_or_cpu(
    encoder: nn.Module,
    tensor_cpu: torch.Tensor,
) -> np.ndarray:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(dev).eval()
    try:
        with torch.no_grad():
            xb = tensor_cpu.to(dev)
            emb = encoder(xb).cpu().numpy()
    finally:
        if dev.type == "cuda":
            encoder.to(CPU_DEVICE)
    return emb


@gpu_decorator
def _run_mlp_gpu_or_cpu(
    model: nn.Module,
    x_np: np.ndarray,
) -> np.ndarray:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    try:
        with torch.no_grad():
            xb = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)).to(dev)
            probs = torch.softmax(model(xb), dim=-1).squeeze(0).cpu().numpy()
    finally:
        if dev.type == "cuda":
            model.to(CPU_DEVICE)
    return probs


# ---------------- Image & Feature Preprocessing ----------------
def _extract_pil_image(img_obj: Any) -> Image.Image:
    if isinstance(img_obj, str):
        return Image.open(img_obj).convert("RGB")
    if isinstance(img_obj, np.ndarray):
        return Image.fromarray(img_obj).convert("RGB")
    if isinstance(img_obj, Image.Image):
        return img_obj.convert("RGB")
    raise ValueError(f"Unsupported image payload type: {type(img_obj).__name__}")


def prepare_crop(
    annot_value: dict[str, Any] | None,
    use_box: bool = True,
) -> tuple[np.ndarray, Image.Image, str]:
    if not annot_value or annot_value.get("image") is None:
        raise ValueError("Please upload an image first.")

    pil_img = _extract_pil_image(annot_value["image"])
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    boxes = annot_value.get("boxes") or []
    if use_box and len(boxes) > 0:
        box = boxes[0]
        bx1 = max(0, min(w - 1, int(round(float(box["xmin"])))))
        by1 = max(0, min(h - 1, int(round(float(box["ymin"])))))
        bx2 = max(bx1 + 1, min(w, int(round(float(box["xmax"])))))
        by2 = max(by1 + 1, min(h, int(round(float(box["ymax"])))))
        sub = bgr[by1:by2, bx1:bx2]
        if (bx2 - bx1) * (by2 - by1) < IMG_SIZE * IMG_SIZE:
            cx = (bx1 + bx2) / 2.0
            cy = (by1 + by2) / 2.0
            sx1 = max(0, int(round(cx - IMG_SIZE / 2.0)))
            sy1 = max(0, int(round(cy - IMG_SIZE / 2.0)))
            sx2 = min(w, sx1 + IMG_SIZE)
            sy2 = min(h, sy1 + IMG_SIZE)
            sx1 = max(0, sx2 - IMG_SIZE)
            sy1 = max(0, sy2 - IMG_SIZE)
            sub = bgr[sy1:sy2, sx1:sx2]
        crop_bgr = cv2.resize(sub, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LANCZOS4)
        prep_info = f"crop_mode=box ({bx1},{by1})->({bx2},{by2}) resized to {IMG_SIZE}x{IMG_SIZE}"
    else:
        crop_bgr = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LANCZOS4)
        prep_info = f"crop_mode=resize ({w}x{h} -> {IMG_SIZE}x{IMG_SIZE})"

    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return crop_bgr, Image.fromarray(crop_rgb), prep_info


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


def extract_hog_glcm_vector(bgr_crop: np.ndarray) -> np.ndarray:
    rgb_norm = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    gray = rgb2gray(rgb_norm)
    hog_vec = extract_hog_features(gray)
    glcm_vec = extract_glcm_features(gray)
    return np.concatenate([hog_vec, glcm_vec]).astype(np.float64)


# ---------------- Model Definitions & Artifact Loading ----------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = N_CLASSES, hidden=MLP_HIDDEN, dropout=MLP_DROPOUT):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_encoder(pretrained: bool) -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.mobilenet_v2(weights=weights)
    return nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())


def _to_numpy_1d(arr: Any) -> np.ndarray | None:
    if arr is None:
        return None
    if hasattr(arr, "to_numpy"):
        return arr.to_numpy().astype(np.float64)
    return np.asarray(arr, dtype=np.float64)


class ModelBundle:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.loaded_notes: list[str] = []
        self.missing_notes: list[str] = []

        self.enc_frozen: nn.Module | None = None
        self.enc_scratch: nn.Module | None = None

        self.sc_frozen = self._load_joblib("frozen_embedding_scaler.joblib", "Frozen embedding scaler")
        self.sc_scratch = self._load_joblib("scratch_embedding_scaler.joblib", "Scratch embedding scaler")
        self.ds_stats = self._load_joblib("dataset_mean_std.joblib", "Dataset mean/std stats")
        self.tab_prep = self._load_joblib("hog_glcm_preprocessing.joblib", "HOG+GLCM winsor/RobustScaler/PCA")

        self.mlp_frozen = self._load_mlp("e1_frozen_mlp.pt", in_dim=1280, label="E1 Frozen MLP")
        self.mlp_scratch = self._load_mlp("e2_scratch_mlp.pt", in_dim=1280, label="E2 Scratch MLP")

        e3_in_dim = None
        if isinstance(self.tab_prep, dict) and "pca" in self.tab_prep:
            e3_in_dim = int(self.tab_prep["pca"].n_components_)
        self.mlp_hog_glcm = self._load_mlp("e3_hog_glcm_mlp.pt", in_dim=e3_in_dim, label="E3 HOG+GLCM MLP")

        frozen_enc_path = self.out_dir / "e1_frozen_mobilenetv2.pt"
        if frozen_enc_path.is_file():
            enc = make_encoder(pretrained=False)
            enc.load_state_dict(torch.load(frozen_enc_path, map_location=CPU_DEVICE))
            self.enc_frozen = enc.to(CPU_DEVICE).eval()
            self.loaded_notes.append("E1 Frozen MobileNetV2 weights")
        elif self.mlp_frozen is not None or any(
            (self.out_dir / f"e4_frozen_{m}.joblib").is_file() for m in ("SVM", "RandomForest", "CatBoost")
        ):
            enc = make_encoder(pretrained=True)
            self.enc_frozen = enc.to(CPU_DEVICE).eval()
            self.loaded_notes.append("Frozen MobileNetV2 (ImageNet1K_V1 fallback)")
        else:
            self.missing_notes.append("Frozen MobileNetV2 encoder/heads")

        scratch_enc_path = self.out_dir / "e2_scratch_mobilenetv2.pt"
        if scratch_enc_path.is_file():
            enc = make_encoder(pretrained=False)
            enc.load_state_dict(torch.load(scratch_enc_path, map_location=CPU_DEVICE))
            self.enc_scratch = enc.to(CPU_DEVICE).eval()
            self.loaded_notes.append("E2 Scratch MobileNetV2 weights")
        else:
            self.missing_notes.append("e2_scratch_mobilenetv2.pt")

        self.classic: dict[str, dict[str, Any]] = {"e4_frozen": {}, "e5_scratch": {}, "e6_hog_glcm": {}}
        for prefix, exp_label in [
            ("e4_frozen", "E4 Frozen + Classic ML"),
            ("e5_scratch", "E5 Scratch + Classic ML"),
            ("e6_hog_glcm", "E6 HOG+GLCM + Classic ML"),
        ]:
            for clf_name in ("SVM", "RandomForest", "CatBoost"):
                clf = self._load_joblib(f"{prefix}_{clf_name}.joblib", f"{exp_label} ({clf_name})", quiet_missing=True)
                if clf is not None:
                    self.classic[prefix][clf_name] = clf

    def _load_joblib(self, filename: str, label: str, quiet_missing: bool = False) -> Any:
        p = self.out_dir / filename
        if not p.is_file():
            if not quiet_missing:
                self.missing_notes.append(filename)
            return None
        try:
            obj = joblib.load(p)
            self.loaded_notes.append(label)
            return obj
        except Exception as exc:
            self.missing_notes.append(f"{filename} (error: {exc})")
            return None

    def _load_mlp(self, filename: str, in_dim: int | None, label: str) -> MLP | None:
        p = self.out_dir / filename
        if not p.is_file():
            self.missing_notes.append(filename)
            return None
        if in_dim is None:
            self.missing_notes.append(f"{filename} (missing input dim / PCA)")
            return None
        try:
            model = MLP(in_dim=in_dim, n_classes=N_CLASSES)
            model.load_state_dict(torch.load(p, map_location=CPU_DEVICE))
            model.to(CPU_DEVICE).eval()
            self.loaded_notes.append(label)
            return model
        except Exception as exc:
            self.missing_notes.append(f"{filename} (error: {exc})")
            return None

    def available_pipelines(self) -> list[str]:
        avail: list[str] = []
        if self.enc_frozen is not None and self.sc_frozen is not None and self.mlp_frozen is not None:
            avail.append("1. Frozen MobileNetV2 + MLP")
        if self.enc_scratch is not None and isinstance(self.ds_stats, dict) and self.mlp_scratch is not None:
            avail.append("2. Scratch MobileNetV2 + MLP")
        if self.tab_prep is not None and self.mlp_hog_glcm is not None:
            avail.append("3. HOG+GLCM + MLP")
        if self.enc_frozen is not None and self.sc_frozen is not None and self.classic["e4_frozen"]:
            avail.append("4. Frozen MobileNetV2 + Classic ML")
        if (
            self.enc_scratch is not None
            and isinstance(self.ds_stats, dict)
            and self.sc_scratch is not None
            and self.classic["e5_scratch"]
        ):
            avail.append("5. Scratch MobileNetV2 + Classic ML")
        if self.tab_prep is not None and self.classic["e6_hog_glcm"]:
            avail.append("6. HOG+GLCM + Classic ML")
        return avail

    def classic_models_for(self, pipeline: str) -> list[str]:
        mapping = {
            "4. Frozen MobileNetV2 + Classic ML": "e4_frozen",
            "5. Scratch MobileNetV2 + Classic ML": "e5_scratch",
            "6. HOG+GLCM + Classic ML": "e6_hog_glcm",
        }
        prefix = mapping.get(pipeline)
        if not prefix:
            return ["MLP"]
        names = list(self.classic[prefix].keys())
        return names if names else ["None available"]

    def _encode_image(self, bgr_crop: np.ndarray, encoder: nn.Module, mean: list[float], std: list[float]) -> np.ndarray:
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
        tensor = TF.normalize(tensor, mean=mean, std=std).unsqueeze(0)
        return _run_encoder_gpu_or_cpu(encoder, tensor)

    def _transform_hog_glcm(self, bgr_crop: np.ndarray) -> np.ndarray:
        assert isinstance(self.tab_prep, dict)
        vec = extract_hog_glcm_vector(bgr_crop).reshape(1, -1)
        vec = np.where(np.isfinite(vec), vec, np.nan)

        med = _to_numpy_1d(self.tab_prep.get("med"))
        if med is not None and med.shape[0] == vec.shape[1]:
            nan_mask = ~np.isfinite(vec)
            if np.any(nan_mask):
                vec = np.where(nan_mask, med.reshape(1, -1), vec)
        else:
            vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

        lo = _to_numpy_1d(self.tab_prep.get("winsor_lo"))
        hi = _to_numpy_1d(self.tab_prep.get("winsor_hi"))
        if lo is not None and hi is not None and lo.shape[0] == vec.shape[1] and hi.shape[0] == vec.shape[1]:
            vec = np.clip(vec, lo.reshape(1, -1), hi.reshape(1, -1))

        scaled = self.tab_prep["robust"].transform(vec)
        proj = self.tab_prep["pca"].transform(scaled.astype(np.float32))
        return proj

    @staticmethod
    def _estimator_probs(est: Any, X: np.ndarray) -> dict[str, float]:
        if hasattr(est, "predict_proba"):
            probs = np.asarray(est.predict_proba(X), dtype=np.float64).ravel()
            classes = getattr(est, "classes_", np.arange(len(probs)))
            out = {c: 0.0 for c in CLASSES}
            for idx, p in zip(classes, probs):
                cls_name = CLASSES[int(idx)] if int(idx) < len(CLASSES) else str(idx)
                out[cls_name] = float(p)
            return out

        if hasattr(est, "decision_function"):
            scores = np.asarray(est.decision_function(X), dtype=np.float64).ravel()
            exp_s = np.exp(scores - np.max(scores))
            probs = exp_s / np.sum(exp_s)
            classes = getattr(est, "classes_", np.arange(len(probs)))
            out = {c: 0.0 for c in CLASSES}
            for idx, p in zip(classes, probs):
                cls_name = CLASSES[int(idx)] if int(idx) < len(CLASSES) else str(idx)
                out[cls_name] = float(p)
            return out

        pred = int(np.asarray(est.predict(X)).ravel()[0])
        out = {c: 0.0 for c in CLASSES}
        if 0 <= pred < len(CLASSES):
            out[CLASSES[pred]] = 1.0
        return out

    def _mlp_probs(self, model: MLP, X: np.ndarray) -> dict[str, float]:
        probs = _run_mlp_gpu_or_cpu(model, X)
        return {CLASSES[i]: float(probs[i]) for i in range(N_CLASSES)}

    def predict(
        self,
        bgr_crop: np.ndarray,
        pipeline: str,
        classic_model: str,
    ) -> dict[str, float]:
        if pipeline == "1. Frozen MobileNetV2 + MLP":
            assert self.enc_frozen is not None and self.sc_frozen is not None and self.mlp_frozen is not None
            emb = self._encode_image(bgr_crop, self.enc_frozen, IMAGENET_MEAN, IMAGENET_STD)
            x = self.sc_frozen.transform(emb)
            return self._mlp_probs(self.mlp_frozen, x)

        if pipeline == "2. Scratch MobileNetV2 + MLP":
            assert self.enc_scratch is not None and isinstance(self.ds_stats, dict) and self.mlp_scratch is not None
            mean = list(self.ds_stats["mean"])
            std = list(self.ds_stats["std"])
            emb = self._encode_image(bgr_crop, self.enc_scratch, mean, std)
            return self._mlp_probs(self.mlp_scratch, emb)

        if pipeline == "3. HOG+GLCM + MLP":
            assert self.mlp_hog_glcm is not None
            x = self._transform_hog_glcm(bgr_crop)
            return self._mlp_probs(self.mlp_hog_glcm, x)

        if pipeline == "4. Frozen MobileNetV2 + Classic ML":
            assert self.enc_frozen is not None and self.sc_frozen is not None
            est = self.classic["e4_frozen"][classic_model]
            emb = self._encode_image(bgr_crop, self.enc_frozen, IMAGENET_MEAN, IMAGENET_STD)
            x = self.sc_frozen.transform(emb)
            return self._estimator_probs(est, x)

        if pipeline == "5. Scratch MobileNetV2 + Classic ML":
            assert self.enc_scratch is not None and isinstance(self.ds_stats, dict) and self.sc_scratch is not None
            est = self.classic["e5_scratch"][classic_model]
            mean = list(self.ds_stats["mean"])
            std = list(self.ds_stats["std"])
            emb = self._encode_image(bgr_crop, self.enc_scratch, mean, std)
            x = self.sc_scratch.transform(emb)
            return self._estimator_probs(est, x)

        if pipeline == "6. HOG+GLCM + Classic ML":
            est = self.classic["e6_hog_glcm"][classic_model]
            x = self._transform_hog_glcm(bgr_crop)
            return self._estimator_probs(est, x)

        raise ValueError(f"Unsupported pipeline: {pipeline}")


BUNDLE = ModelBundle(OUT_DIR)
AVAILABLE_PIPELINES = BUNDLE.available_pipelines()


def on_pipeline_change(pipeline: str) -> gr.Dropdown:
    choices = BUNDLE.classic_models_for(pipeline)
    return gr.Dropdown(
        choices=choices,
        value=choices[0] if choices else None,
        interactive=(pipeline.endswith("Classic ML")),
    )


def run_inference(
    annot_value: dict[str, Any] | None,
    use_box: bool,
    pipeline: str | None,
    classic_model: str | None,
) -> tuple[Image.Image | None, dict[str, float] | None, str]:
    if not annot_value or annot_value.get("image") is None:
        return None, None, "Please upload an image first."
    if not pipeline:
        return (
            None,
            None,
            f"No ready model artifacts found in '{OUT_DIR}'. Place your trained .pt and .joblib files there and restart.",
        )

    try:
        bgr_crop, preview_pil, prep_info = prepare_crop(annot_value, use_box=use_box)
        probs = BUNDLE.predict(bgr_crop, pipeline=pipeline, classic_model=classic_model or "SVM")
        top_class = max(probs.items(), key=lambda kv: kv[1])[0]
        summary = (
            f"Prediction: **{top_class}** | Pipeline: `{pipeline}` "
            f"({classic_model if pipeline.endswith('Classic ML') else 'MLP'}) | {prep_info}"
        )
        return preview_pil, probs, summary
    except Exception as exc:
        return None, None, f"Inference error: {exc}"


def status_markdown() -> str:
    loaded = ", ".join(sorted(set(BUNDLE.loaded_notes))) or "None"
    missing = ", ".join(sorted(set(BUNDLE.missing_notes))) or "None"
    return (
        f"**Startup Device:** `{CPU_DEVICE}` (ZeroGPU enabled for PyTorch inference) | **Artifacts dir:** `{OUT_DIR}`\n\n"
        f"- **Loaded:** {loaded}\n"
        f"- **Not found / optional:** {missing}"
    )


with gr.Blocks(title="Road Defect Classifier") as demo:
    gr.Markdown("# Road Defect Classifier (HOG+GLCM & MobileNetV2)")
    gr.Markdown(status_markdown())

    with gr.Row():
        with gr.Column(scale=1):
            inp_annot = image_annotator(
                label="Input Road / Defect Image (Draw Bounding Box)",
                image_type="pil",
                single_box=True,
                show_remove_button=True,
            )
            use_box_chk = gr.Checkbox(
                label="Crop to drawn bounding box (uncheck to resize full image)",
                value=True,
            )
            pipeline_dd = gr.Dropdown(
                label="Experiment Pipeline",
                choices=AVAILABLE_PIPELINES,
                value=AVAILABLE_PIPELINES[0] if AVAILABLE_PIPELINES else None,
            )
            initial_classic = BUNDLE.classic_models_for(AVAILABLE_PIPELINES[0]) if AVAILABLE_PIPELINES else ["SVM"]
            classic_dd = gr.Dropdown(
                label="Classifier Head (for Classic ML pipelines)",
                choices=initial_classic,
                value=initial_classic[0],
                interactive=bool(AVAILABLE_PIPELINES and AVAILABLE_PIPELINES[0].endswith("Classic ML")),
            )
            run_btn = gr.Button("Classify Defect", variant="primary")

        with gr.Column(scale=1):
            out_crop = gr.Image(type="pil", label="Preprocessed 224×224 Crop")
            out_label = gr.Label(num_top_classes=N_CLASSES, label="Predicted Class Scores")
            out_status = gr.Markdown()

    pipeline_dd.change(fn=on_pipeline_change, inputs=[pipeline_dd], outputs=[classic_dd])
    run_btn.click(
        fn=run_inference,
        inputs=[
            inp_annot,
            use_box_chk,
            pipeline_dd,
            classic_dd,
        ],
        outputs=[out_crop, out_label, out_status],
    )

if __name__ == "__main__":
    demo.launch()