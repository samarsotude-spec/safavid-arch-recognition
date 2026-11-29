# CELL 55 — reproduce HOG v2 validation, then evaluate held-out test
# CPU only | no fitting | resumable | preserves existing artifacts

CELL55_SOURCE = get_ipython().history_manager.input_hist_raw[-1]

from pathlib import Path
from zipfile import ZipFile
import hashlib, io, json, os, tempfile, warnings
import numpy as np
import pandas as pd
import PIL, joblib, sklearn, skimage
from PIL import Image, ImageFile
from skimage.feature import hog
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    confusion_matrix, precision_recall_fscore_support,
    roc_auc_score, average_precision_score,
)
from tqdm.auto import tqdm
from google.colab import drive

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/Phase2_site_seed42_v1_decodeQC1")
RUN = ROOT / "experiments/protocol_v2_seed2026"
MODEL_DIR = RUN / "HOG_LinearSVM"
OUT = MODEL_DIR / "test_original_v2_margin0_v1"
ZIP_PATH = ROOT / "Phase2_site_seed42_v1_decodeQC1.zip"

AUDIT_PATH = (
    MODEL_DIR / "artifact_audit_v1"
    / "audit_20261120T073119572180Z.json"
)
AUDIT_SHA = "68c640ecf83df2d0808f7a5f7e6bca0733937412700a9248a4d87d87b4578e88"
PIPE_SHA = "48b306d2d2efbf72036b8c69bfecc9580980c4faceac467953422b97e185e36c"
MANIFEST_SHA = "b343c88a612bde56aebd9360ae9fff659a5027662fb6f6667b29481a14aa091e"
PROTO_SHA = "e57961650f1dab0915f3e0c67a83e1b3e97fbac3c4ea01d4a0cff549adf3819a"

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def encode(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True,
                   indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")

def checked(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f"File hash mismatch: {path}")
    return raw

def save_once(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == raw, f"Existing result differs: {path}")
        return
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".hog_eval_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")

def column(frame, options):
    found = [c for c in options if c in frame.columns]
    require(len(found) == 1, f"Unexpected prediction columns: {list(frame)}")
    return found[0]

# ---------- Restore verified metadata and pipeline ----------
audit = json.loads(checked(AUDIT_PATH, AUDIT_SHA))
info_sha = audit["json_documents"]["HOG_LinearSVM/run_info.json"]["sha256"]
info = json.loads(checked(MODEL_DIR / "run_info.json", info_sha))
protocol = json.loads(checked(RUN / "protocol.json", PROTO_SHA))

require(
    info["manifest_sha256"] == MANIFEST_SHA
    and info["protocol_sha256"] == PROTO_SHA
    and info["class_to_index"] == {"NonSafavid": 0, "Safavid": 1},
    "Run metadata mismatch."
)
require(
    info["geometry"] == protocol["image_geometry"]
    and info["hog"] == protocol["hog_linear_svm"]["hog"],
    "HOG/preprocessing metadata mismatch."
)

versions = {
    "Pillow": PIL.__version__,
    "joblib": joblib.__version__,
    "numpy": np.__version__,
    "scikit-image": skimage.__version__,
    "scikit-learn": sklearn.__version__,
}
differences = {
    k: {"saved": v, "current": versions.get(k)}
    for k, v in info["versions"].items()
    if versions.get(k) != v
}
require(not differences, f"Library versions differ; send output: {differences}")

pipeline_raw = checked(MODEL_DIR / "best_pipeline.joblib", PIPE_SHA)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    bundle = joblib.load(io.BytesIO(pipeline_raw))
for warning in caught:
    print("LOAD WARNING:", warning.message)

require(isinstance(bundle, dict), "Unexpected saved pipeline container.")
require(bundle["run_info"] == info, "Pipeline/run_info mismatch.")
pipeline = bundle["pipeline"]
require(
    list(pipeline.named_steps) == ["scaler", "svm"],
    "Unexpected pipeline steps."
)
scaler = pipeline.named_steps["scaler"]
svm = pipeline.named_steps["svm"]

require(np.array_equal(pipeline.classes_, [0, 1]), "Class order differs.")
require(pipeline.n_features_in_ == 26244, "Feature dimension differs.")
require(float(svm.C) == 0.001, "Selected C differs.")
require(
    all(svm.get_params()[k] == v for k, v in info["svm_parameters"].items()),
    "SVM parameters differ."
)
require(
    np.all(np.asarray(scaler.n_samples_seen_) == 3214),
    "Scaler fitted sample count differs from train size."
)

# ---------- Manifest and saved validation ----------
with ZipFile(ZIP_PATH) as z:
    manifest_raw = z.read("metadata/split_manifest.csv")
require(sha(manifest_raw) == MANIFEST_SHA, "Manifest mismatch.")
manifest = pd.read_csv(
    io.BytesIO(manifest_raw), dtype=str, keep_default_na=False
)
require(
    len(manifest) == 4592
    and manifest.ImageID.is_unique
    and manifest.ArchivePath.is_unique
    and manifest.SplitGroup.nunique() == 639
    and manifest.groupby("SplitGroup").Split.nunique().max() == 1,
    "Manifest count, IDs, paths or group separation differs."
)

parts = {}
for split, counts, groups in [
    ("train", {"NonSafavid": 1589, "Safavid": 1625}, 448),
    ("val", {"NonSafavid": 227, "Safavid": 232}, 64),
    ("test", {"NonSafavid": 454, "Safavid": 465}, 127),
]:
    rows = manifest[manifest.Split == split].sort_values("ImageID").copy()
    require(
        rows.Class.value_counts().to_dict() == counts
        and rows.SplitGroup.nunique() == groups,
        f"Wrong {split} counts."
    )
    rows["TrueLabel"] = rows.Class.map({"NonSafavid": 0, "Safavid": 1})
    parts[split] = rows.reset_index(drop=True)

reference_raw = (MODEL_DIR / "best_validation_predictions.csv").read_bytes()
reference = pd.read_csv(io.BytesIO(reference_raw), dtype={"ImageID": str})
require(
    len(reference) == 459 and reference.ImageID.is_unique
    and set(reference.ImageID) == set(parts["val"].ImageID),
    "Saved validation IDs differ."
)
parts["val"] = (
    parts["val"].set_index("ImageID").loc[reference.ImageID].reset_index()
)
ref_y = pd.to_numeric(reference[column(reference, ["TrueLabel", "y_true"])]).to_numpy()
ref_p = pd.to_numeric(reference[column(reference, ["PredictedLabel", "y_pred"])]).to_numpy()
ref_s = pd.to_numeric(reference[column(reference, ["SafavidScore", "Safavid_score"])]).to_numpy()

require(
    np.array_equal(ref_y, parts["val"].TrueLabel)
    and np.array_equal(reference.SplitGroup, parts["val"].SplitGroup)
    and np.isfinite(ref_s).all()
    and np.array_equal(ref_p, (ref_s > 0).astype(int)),
    "Saved validation metadata or decision rule differs."
)
require(
    np.array_equal(
        confusion_matrix(ref_y, ref_p, labels=[0, 1]),
        [[114, 113], [111, 121]]
    ),
    "Saved validation differs from reported HOG result."
)

# Lock implementation and decision rule before any new test inference.
plan = {
    "model": "HOG_LinearSVM",
    "protocol": "original v2 baseline",
    "protocol_sha256": PROTO_SHA,
    "manifest_sha256": MANIFEST_SHA,
    "pipeline_sha256": PIPE_SHA,
    "run_info_sha256": info_sha,
    "reference_predictions_sha256": sha(reference_raw),
    "source_sha256": sha(CELL55_SOURCE.encode("utf-8")),
    "versions": versions,
    "C": 0.001,
    "decision": "Safavid if decision_function > 0; otherwise NonSafavid",
    "score_type": "uncalibrated decision margin, not probability",
    "geometry": info["geometry"],
    "grayscale": info["grayscale"],
    "hog": info["hog"],
    "exif_transpose": False,
    "views": 1,
    "chunk_images": 64,
    "validation_score_atol": 1e-7,
    "validation_score_rtol": 1e-6,
    "training": False,
    "test_based_selection": False,
    "prior_test_access": [
        "v3 ResNet50 exploratory test",
        "v11 frozen DINOv2-Base test",
        "v6 three-model test"
    ],
}
plan_raw = encode(plan)
plan_sha = sha(plan_raw)
save_once(OUT / "evaluation_plan.json", plan_raw)
save_once(OUT / "evaluation_cell.py", CELL55_SOURCE.encode("utf-8"))
print("HOG TEST RULE LOCKED | C=0.001 | decision margin > 0")
print("Plan SHA-256:", plan_sha)

# ---------- Exact original single-view preprocessing ----------
ImageFile.LOAD_TRUNCATED_IMAGES = False
hog_kwargs = dict(info["hog"])
for key in ["pixels_per_cell", "cells_per_block"]:
    hog_kwargs[key] = tuple(hog_kwargs[key])

def extract_hog(raw):
    with Image.open(io.BytesIO(raw)) as source:
        source.seek(0)
        source.load()
        # Intentionally reproduce recorded v2: no EXIF transpose.
        rgb = source.convert("RGB")
    try:
        width, height = rgb.size
        scale = 224 / max(width, height)
        size = (
            max(1, round(width * scale)),
            max(1, round(height * scale))
        )
        resized = rgb.resize(size, resample=Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (224, 224), (124, 116, 104))
        try:
            canvas.paste(
                resized, ((224 - size[0]) // 2, (224 - size[1]) // 2)
            )
            gray_image = canvas.convert("L")
            try:
                gray = np.asarray(gray_image, dtype=np.float32) / np.float32(255)
            finally:
                gray_image.close()
        finally:
            resized.close()
            canvas.close()
    finally:
        rgb.close()

    features = np.asarray(hog(gray, **hog_kwargs), dtype=np.float32)
    require(
        features.shape == (26244,) and np.isfinite(features).all(),
        "Invalid HOG vector."
    )
    return features

def evaluate_split(split):
    rows = parts[split]
    score_blocks, pred_blocks, chunk_records = [], [], []
    with ZipFile(ZIP_PATH) as z:
        with tqdm(total=len(rows), desc=f"HOG {split}", unit="img") as bar:
            for start in range(0, len(rows), 64):
                block = rows.iloc[start:start + 64]
                path = OUT / "prediction_chunks" / f"{split}_{start:05d}.npz"

                if not path.exists():
                    features = []
                    for r in block.to_dict("records"):
                        try:
                            raw = z.read(r["ArchivePath"])
                            require(
                                sha(raw) == r["WorkingSHA256"].strip().lower(),
                                "Image SHA mismatch."
                            )
                            features.append(extract_hog(raw))
                        except Exception as exc:
                            raise RuntimeError(
                                f"ImageID={r['ImageID']} | {r['ArchivePath']} | {exc}"
                            ) from exc

                    x = np.stack(features)
                    scores = np.asarray(pipeline.decision_function(x), dtype=np.float64)
                    predictions = np.asarray(pipeline.predict(x), dtype=np.int64)
                    require(
                        np.isfinite(scores).all()
                        and np.array_equal(predictions, (scores > 0).astype(int)),
                        "Invalid margins or decision rule."
                    )
                    buffer = io.BytesIO()
                    np.savez_compressed(
                        buffer,
                        ImageID=block.ImageID.to_numpy(dtype=str),
                        TrueLabel=block.TrueLabel.to_numpy(dtype=np.int64),
                        scores=scores,
                        predictions=predictions,
                        plan_sha256=np.asarray(plan_sha),
                        scores_sha256=np.asarray(sha(scores.tobytes())),
                    )
                    save_once(path, buffer.getvalue())
                    del features, x

                chunk_raw = path.read_bytes()
                with np.load(io.BytesIO(chunk_raw), allow_pickle=False) as data:
                    scores = data["scores"].copy()
                    predictions = data["predictions"].copy()
                    require(
                        data["plan_sha256"].item() == plan_sha
                        and np.array_equal(data["ImageID"], block.ImageID)
                        and np.array_equal(data["TrueLabel"], block.TrueLabel),
                        f"Wrong cached chunk: {path}"
                    )
                    require(
                        scores.shape == (len(block),)
                        and np.isfinite(scores).all()
                        and sha(scores.tobytes()) == data["scores_sha256"].item()
                        and np.array_equal(predictions, (scores > 0).astype(int)),
                        f"Invalid cached predictions: {path}"
                    )

                score_blocks.append(scores)
                pred_blocks.append(predictions)
                chunk_records.append({
                    "file": path.name, "sha256": sha(chunk_raw),
                    "images": len(block),
                })
                bar.update(len(block))

    return np.concatenate(score_blocks), np.concatenate(pred_blocks), chunk_records

# ---------- Validation gate: stop before test if reproduction differs ----------
val_scores, val_pred, val_chunks = evaluate_split("val")
require(
    np.array_equal(val_pred, ref_p),
    "Validation predicted labels differ; test NOT started. Send output."
)
max_difference = float(np.max(np.abs(val_scores - ref_s)))
require(
    np.allclose(val_scores, ref_s, atol=1e-7, rtol=1e-6),
    f"Validation margins differ (max={max_difference}); test NOT started."
)
val_f1 = float(f1_score(ref_y, val_pred, average="macro"))
save_once(
    OUT / "validation_reproduction.json",
    encode({
        "plan_sha256": plan_sha,
        "images": 459,
        "identical_predicted_labels": True,
        "maximum_margin_difference": max_difference,
        "macro_F1": val_f1,
        "chunks": val_chunks,
    })
)
print(
    f"VALIDATION VERIFIED | 459 predictions matched | "
    f"macro-F1={val_f1:.6f} | max margin difference={max_difference:.3g}"
)

# ---------- Test: unchanged train-fitted pipeline ----------
test_scores, test_pred, test_chunks = evaluate_split("test")
rows = parts["test"]
y = rows.TrueLabel.to_numpy(dtype=np.int64)

group = pd.DataFrame({
    "SplitGroup": rows.SplitGroup, "correct": test_pred == y
}).groupby("SplitGroup").agg(
    Images=("correct", "size"), Accuracy=("correct", "mean")
).reset_index()

metrics = {
    "accuracy": float(accuracy_score(y, test_pred)),
    "balanced_accuracy": float(balanced_accuracy_score(y, test_pred)),
    "macro_F1": float(f1_score(y, test_pred, average="macro")),
    "mean_group_accuracy": float(group.Accuracy.mean()),
    "ROC_AUC": float(roc_auc_score(y, test_scores)),
    "average_precision": float(average_precision_score(y, test_scores)),
    "correct_images": int((test_pred == y).sum()),
}

precision, recall, f1, support = precision_recall_fscore_support(
    y, test_pred, labels=[0, 1], zero_division=0
)
per_class = pd.DataFrame({
    "Class": ["NonSafavid", "Safavid"],
    "Precision": precision, "Recall": recall, "F1": f1, "Support": support,
})
cm = confusion_matrix(y, test_pred, labels=[0, 1])
confusion = pd.DataFrame({
    "True_class": ["NonSafavid", "Safavid"],
    "Pred_NonSafavid": cm[:, 0], "Pred_Safavid": cm[:, 1],
})
predictions = rows[
    ["ImageID", "Class", "SplitGroup", "ArchivePath", "TrueLabel"]
].copy()
predictions["PredictedLabel"] = test_pred
predictions["SafavidScore"] = test_scores
predictions["ScoreType"] = "decision_margin"

output_hashes = {}
for filename, frame in {
    "test_predictions.csv": predictions,
    "per_class_metrics.csv": per_class,
    "confusion_matrix.csv": confusion,
    "group_accuracy.csv": group,
}.items():
    raw = csv_bytes(frame)
    save_once(OUT / filename, raw)
    output_hashes[filename] = sha(raw)

save_once(
    OUT / "test_summary.json",
    encode({
        "model": "HOG_LinearSVM",
        "protocol": "original v2 single-view, no EXIF transpose",
        "plan_sha256": plan_sha,
        "pipeline_sha256": PIPE_SHA,
        "test_images": 919, "test_groups": 127,
        "metrics": metrics,
        "chunks": test_chunks,
        "output_files_sha256": output_hashes,
        "training": False,
        "test_based_selection": False,
    })
)

print("\nCELL 55 COMPLETE | HOG + Linear SVM | original v2 baseline")
print(pd.DataFrame([metrics]).round(6).to_string(index=False))
print("\nPER-CLASS METRICS")
print(per_class.round(6).to_string(index=False))
print("\nCONFUSION MATRIX — rows=true, columns=predicted")
print(confusion.to_string(index=False))
print("\nResults:", OUT)
print("No fitting | no threshold search | original v2 preprocessing retained")