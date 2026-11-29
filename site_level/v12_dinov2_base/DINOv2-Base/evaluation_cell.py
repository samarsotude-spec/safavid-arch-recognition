# CELL 60 — matched-v6 DINOv2-Base: validation reproduction + test
# No training | selected epoch 9 | fixed threshold 0.5 | resumable

CELL60_SOURCE = get_ipython().history_manager.input_hist_raw[-1]

from pathlib import Path
from zipfile import ZipFile
import gc, hashlib, importlib.util, io, json, os, platform, sys, tempfile
import numpy as np
import pandas as pd
import PIL, sklearn, torch, torchvision, transformers
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    confusion_matrix, precision_recall_fscore_support,
    roc_auc_score, average_precision_score,
)
from tqdm.auto import tqdm
from google.colab import drive

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/Phase2_site_seed42_v1_decodeQC1")
EXP = ROOT / "experiments"
RUN = EXP / "protocol_v12_dinov2base_matched_v6_seed2026"
V6 = EXP / "protocol_v6_multiview_finetune_seed2026"
MODEL_DIR = RUN / "DINOv2-Base"
OUT = MODEL_DIR / "test_epoch09_threshold05_v1"
LOCAL = Path("/content/Phase2_site_seed42_v1_decodeQC1")
NAME = "DINOv2-Base"

EXPECTED = {
    "protocol_sha256":
        "90197123e5b8d186f325c08cf6ec20a27b47cb1ea77567afe88c26871fcd3a90",
    "implementation_sha256":
        "676f39b40006e4e0417f1bf15fb44f952da0a3ab4ff19ebf9df8f94a8f35548b",
    "training_source_sha256":
        "bd30b20f9c5c9909c87c3815a73a26eb53186cfae21d9b5f8b0f575b3ee2dc9b",
    "gpu_preflight_sha256":
        "6726f9dcd38e041487364d2f3525ce962228223530011f440827913f084bfc9f",
    "parent_protocol_sha256":
        "01deeed892c387d5b4f299c5469cbf03883bcece2a705fcc888e96892643390f",
}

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
    require(sha(raw) == expected, f"Hash mismatch: {path}")
    return raw

def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def save_once(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == raw, f"Existing result differs: {path}")
        return
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".base_test_")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")

# ---------- 1. Restore the exact trained experiment ----------
protocol = json.loads(checked(
    RUN / "protocol.json", EXPECTED["protocol_sha256"]
))
parent = json.loads(checked(
    V6 / "protocol.json", EXPECTED["parent_protocol_sha256"]
))
checked(RUN / "shared_multiview.py", EXPECTED["implementation_sha256"])
checked(RUN / "train_dinov2base_v6.py", EXPECTED["training_source_sha256"])
checked(
    RUN / "shared_train_schedule.csv",
    parent["augmentation"]["schedule_sha256"]
)
preflight = json.loads(checked(
    RUN / "gpu_multiview_preflight.json",
    EXPECTED["gpu_preflight_sha256"]
))

for key in [
    "dataset", "initialization", "views", "augmentation",
    "normalization", "training", "execution", "records", "change_policy",
]:
    require(protocol[key] == parent[key], f"Shared setting differs: {key}")

summary_raw = (MODEL_DIR / "summary.json").read_bytes()
summary = json.loads(summary_raw)
info = json.loads((MODEL_DIR / "run_info.json").read_bytes())

require(
    summary["run_info"] == info
    and info["model"] == NAME
    and info["protocol_sha256"] == EXPECTED["protocol_sha256"]
    and info["implementation_sha256"] == EXPECTED["implementation_sha256"]
    and info["training_cell_sha256"] == EXPECTED["training_source_sha256"]
    and info["environment"] == preflight["signature"]["environment"]
    and info["pretrained"] == protocol["models"][NAME]
    and info["class_to_index"] == {"NonSafavid": 0, "Safavid": 1}
    and summary["completed_epochs"] == 14
    and summary["best_epoch"] == 9
    and summary["best_stage"] == "finetuning"
    and summary["test_evaluated"] is False,
    "Training summary or provenance differs."
)
require(
    np.isclose(
        summary["best_validation_metrics"]["macro_F1"],
        0.697969, atol=5.1e-7, rtol=0
    ),
    "Selected validation result differs."
)

checkpoint_path = MODEL_DIR / "best_epoch_09.pt"
require(
    Path(summary["best_checkpoint"]).resolve() == checkpoint_path.resolve(),
    "Wrong checkpoint path."
)
checkpoint_sha = file_sha(checkpoint_path)

# ---------- 2. Read manifest and validation reference ----------
with ZipFile(protocol["dataset"]["zip_path"]) as archive:
    manifest_raw = archive.read(protocol["dataset"]["manifest_path"])
require(
    sha(manifest_raw) == info["manifest_sha256"],
    "Manifest mismatch."
)
manifest = pd.read_csv(
    io.BytesIO(manifest_raw), dtype=str, keep_default_na=False
)
require(
    len(manifest) == 4592 and manifest.ImageID.is_unique
    and manifest.groupby("SplitGroup").Split.nunique().max() == 1,
    "Manifest count, IDs or group separation differs."
)

parts = {}
for split, counts, groups in [
    ("val", {"NonSafavid": 227, "Safavid": 232}, 64),
    ("test", {"NonSafavid": 454, "Safavid": 465}, 127),
]:
    rows = manifest[manifest.Split == split].sort_values("ImageID").copy()
    require(
        rows.Class.value_counts().to_dict() == counts
        and rows.SplitGroup.nunique() == groups,
        f"Wrong {split} composition."
    )
    rows["TrueLabel"] = rows.Class.map({"NonSafavid": 0, "Safavid": 1})
    parts[split] = rows.reset_index(drop=True)

reference_raw = (MODEL_DIR / "best_validation_predictions.csv").read_bytes()
reference = pd.read_csv(io.BytesIO(reference_raw), dtype={"ImageID": str})
require(
    len(reference) == 459 and reference.ImageID.is_unique
    and set(reference.ImageID) == set(parts["val"].ImageID),
    "Validation reference IDs differ."
)
parts["val"] = (
    parts["val"].set_index("ImageID").loc[reference.ImageID].reset_index()
)
ref_y = reference["y_true"].to_numpy(dtype=int)
ref_p = reference["y_pred"].to_numpy(dtype=int)
ref_s = reference["Safavid_score"].to_numpy(dtype=float)
require(
    np.array_equal(ref_y, parts["val"].TrueLabel)
    and np.array_equal(reference.SplitGroup, parts["val"].SplitGroup)
    and np.isfinite(ref_s).all()
    and np.array_equal(ref_p, (ref_s > 0.5).astype(int)),
    "Saved validation reference differs."
)

plan = {
    "model": NAME,
    "protocol_sha256": EXPECTED["protocol_sha256"],
    "parent_protocol_sha256": EXPECTED["parent_protocol_sha256"],
    "implementation_sha256": EXPECTED["implementation_sha256"],
    "training_source_sha256": EXPECTED["training_source_sha256"],
    "summary_sha256": sha(summary_raw),
    "manifest_sha256": info["manifest_sha256"],
    "checkpoint_sha256": checkpoint_sha,
    "checkpoint_epoch": 9,
    "checkpoint_selection": "Saved validation macro-F1 winner",
    "reference_predictions_sha256": sha(reference_raw),
    "evaluation_source_sha256": sha(CELL60_SOURCE.encode("utf-8")),
    "threshold": 0.5,
    "decision_rule": "Safavid score > 0.5; NonSafavid otherwise",
    "batch_images": 4,
    "views": 5,
    "chunk_images": 64,
    "precision": "FP32; AMP off; TF32 off",
    "training_environment": info["environment"],
    "sklearn": info["sklearn"],
    "validation_score_atol": 1e-6,
    "validation_score_rtol": 1e-5,
    "prior_test_access": [
        "v3 ResNet50",
        "v11 frozen Base",
        "v6 three deep models",
        "v2 HOG-SVM",
    ],
    "training": False,
    "threshold_search": False,
    "test_based_checkpoint_selection": False,
}
plan_raw = encode(plan)
plan_sha = sha(plan_raw)
save_once(OUT / "evaluation_plan.json", plan_raw)
save_once(OUT / "evaluation_cell.py", CELL60_SOURCE.encode("utf-8"))

print("TEST RULE LOCKED | Base epoch=9 | threshold=0.5")
print("Plan SHA-256:", plan_sha)

def chunk_jobs(split):
    rows = parts[split]
    return [
        (
            OUT / "prediction_chunks" / f"{split}_{start:05d}.npz",
            rows.iloc[start:start + 64].copy(),
        )
        for start in range(0, len(rows), 64)
    ]

def read_chunk(path, rows):
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        scores = data["scores"].copy()
        require(
            data["plan_sha256"].item() == plan_sha
            and np.array_equal(data["ImageID"], rows.ImageID)
            and np.array_equal(data["TrueLabel"], rows.TrueLabel),
            f"Cached chunk provenance differs: {path}"
        )
        require(
            scores.shape == (len(rows),)
            and scores.dtype == np.float32
            and np.isfinite(scores).all()
            and ((scores >= 0) & (scores <= 1)).all()
            and sha(scores.tobytes()) == data["scores_sha256"].item(),
            f"Invalid cached scores: {path}"
        )
    return scores, sha(raw)

needs_inference = False
for split in ["val", "test"]:
    cached = 0
    jobs = chunk_jobs(split)
    for path, rows in jobs:
        if path.exists():
            read_chunk(path, rows)
            cached += 1
        else:
            needs_inference = True
    print(f"{split} chunks cached: {cached}/{len(jobs)}")

# ---------- 3. Load the model only if inference is incomplete ----------
model = None
if needs_inference:
    require(torch.cuda.is_available(), "به T4 وصل شو و همین سلول را اجرا کن.")
    environment = {
        "gpu": torch.cuda.get_device_name(0),
        "Python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "transformers": transformers.__version__,
        "Pillow": PIL.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "precision": "FP32; AMP off; TF32 off",
    }
    differences = {
        k: {"saved": value, "current": environment.get(k)}
        for k, value in info["environment"].items()
        if environment.get(k) != value
    }
    require(not differences, f"Environment differs; send output: {differences}")
    require(sklearn.__version__ == info["sklearn"], "sklearn version differs.")

    save_once(
        OUT / "inference_environment.json",
        encode({"plan_sha256": plan_sha, **environment})
    )

    spec = importlib.util.spec_from_file_location(
        "phase2_matched_base_evaluation", RUN / "shared_multiview.py"
    )
    shared = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = shared
    spec.loader.exec_module(shared)

    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    require(
        state["run_info"] == info
        and state["epoch"] == 9
        and state["stage"] == "finetuning"
        and np.isclose(
            state["val_macro_f1"],
            summary["best_validation_metrics"]["macro_F1"],
            atol=1e-12, rtol=0
        ),
        "Checkpoint metadata differs."
    )
    stored_val = pd.DataFrame(state["val_predictions"])
    require(
        np.array_equal(stored_val.ImageID, reference.ImageID)
        and np.array_equal(stored_val.y_pred, ref_p)
        and np.allclose(stored_val.Safavid_score, ref_s, atol=1e-12, rtol=0),
        "Checkpoint validation predictions differ."
    )

    model = shared.MultiViewClassifier(NAME, protocol).float()
    model.load_state_dict(state["model"], strict=True)
    del state
    model.requires_grad_(False)
    model = model.cuda().eval()

def infer_split(split):
    blocks, records = [], []
    with ZipFile(protocol["dataset"]["zip_path"]) as archive:
        with tqdm(total=len(parts[split]), desc=f"Base {split}", unit="img") as bar:
            for path, rows in chunk_jobs(split):
                if not path.exists():
                    require(model is not None, "Model is not loaded.")
                    values = []
                    for start in range(0, len(rows), 4):
                        batch = rows.iloc[start:start + 4]
                        tensors = []
                        for row in batch.to_dict("records"):
                            try:
                                relative = Path(row["ArchivePath"])
                                require(
                                    not relative.is_absolute()
                                    and ".." not in relative.parts,
                                    "Unsafe ArchivePath."
                                )
                                local = LOCAL / relative
                                raw = (
                                    local.read_bytes() if local.exists()
                                    else archive.read(row["ArchivePath"])
                                )
                                require(
                                    sha(raw) == row["WorkingSHA256"].strip().lower(),
                                    "Image SHA mismatch."
                                )
                                if not local.exists():
                                    save_once(local, raw)
                                tensor = shared.load_tensor(
                                    local, protocol, augmentation=None
                                )
                                require(
                                    tensor.shape == (5, 3, 224, 224)
                                    and tensor.dtype == torch.float32
                                    and torch.isfinite(tensor).all().item(),
                                    "Invalid image tensor."
                                )
                                tensors.append(tensor)
                            except Exception as exc:
                                raise RuntimeError(
                                    f"ImageID={row['ImageID']} | {exc}"
                                ) from exc

                        with torch.inference_mode(), torch.autocast(
                            device_type="cuda", enabled=False
                        ):
                            images = torch.stack(tensors).cuda()
                            logits = model(images)
                            require(
                                logits.shape == (len(batch), 2)
                                and logits.dtype == torch.float32
                                and torch.isfinite(logits).all().item(),
                                "Invalid model logits."
                            )
                            values.append(
                                logits.softmax(1)[:, 1].cpu().numpy().copy()
                            )
                            del images, logits
                        del tensors

                    scores = np.concatenate(values)
                    buffer = io.BytesIO()
                    np.savez_compressed(
                        buffer,
                        plan_sha256=np.asarray(plan_sha),
                        ImageID=rows.ImageID.to_numpy(dtype=str),
                        TrueLabel=rows.TrueLabel.to_numpy(dtype=np.int64),
                        scores=scores,
                        scores_sha256=np.asarray(sha(scores.tobytes())),
                    )
                    save_once(path, buffer.getvalue())

                scores, checksum = read_chunk(path, rows)
                blocks.append(scores)
                records.append({
                    "file": path.name, "sha256": checksum, "images": len(rows)
                })
                bar.update(len(rows))

    return np.concatenate(blocks), records

def metrics_for(rows, scores):
    truth = rows.TrueLabel.to_numpy(dtype=int)
    predicted = (scores > 0.5).astype(int)
    group = pd.DataFrame({
        "SplitGroup": rows.SplitGroup,
        "correct": truth == predicted,
    }).groupby("SplitGroup").correct.mean()
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_F1": float(f1_score(
            truth, predicted, labels=[0, 1], average="macro", zero_division=0
        )),
        "mean_group_accuracy": float(group.mean()),
        "ROC_AUC": float(roc_auc_score(truth, scores)),
        "average_precision": float(average_precision_score(truth, scores)),
        "correct_images": int((truth == predicted).sum()),
    }

# ---------- 4. Validation gate, then test ----------
try:
    val_scores, val_chunks = infer_split("val")
    require(
        np.array_equal((val_scores > 0.5).astype(int), ref_p),
        "Validation labels differ; test stopped."
    )
    require(
        np.allclose(val_scores, ref_s, atol=1e-6, rtol=1e-5),
        "Validation scores differ; test stopped."
    )
    val_metrics = metrics_for(parts["val"], val_scores)
    for key, value in summary["best_validation_metrics"].items():
        require(
            np.isclose(val_metrics[key], value, atol=1e-12, rtol=0),
            f"Validation metric differs: {key}"
        )

    save_once(
        OUT / "validation_reproduction.json",
        encode({
            "plan_sha256": plan_sha,
            "identical_labels": True,
            "maximum_score_difference": float(np.max(abs(val_scores - ref_s))),
            "metrics": val_metrics,
            "chunks": val_chunks,
        })
    )
    print(
        f"VALIDATION VERIFIED | 459 labels matched | "
        f"macro-F1={val_metrics['macro_F1']:.6f}"
    )

    test_scores, test_chunks = infer_split("test")
finally:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

rows = parts["test"]
truth = rows.TrueLabel.to_numpy(dtype=int)
predicted = (test_scores > 0.5).astype(int)
metrics = metrics_for(rows, test_scores)

predictions = rows[
    ["ImageID", "Class", "SplitGroup", "ArchivePath", "TrueLabel"]
].copy()
predictions["PredictedLabel"] = predicted
predictions["SafavidScore"] = test_scores

precision, recall, f1, support = precision_recall_fscore_support(
    truth, predicted, labels=[0, 1], zero_division=0
)
per_class = pd.DataFrame({
    "Class": ["NonSafavid", "Safavid"],
    "Precision": precision, "Recall": recall, "F1": f1, "Support": support,
})
cm = confusion_matrix(truth, predicted, labels=[0, 1])
confusion = pd.DataFrame({
    "True_class": ["NonSafavid", "Safavid"],
    "Pred_NonSafavid": cm[:, 0], "Pred_Safavid": cm[:, 1],
})
group = pd.DataFrame({
    "SplitGroup": rows.SplitGroup, "correct": truth == predicted,
}).groupby("SplitGroup").agg(
    Images=("correct", "size"), Accuracy=("correct", "mean")
).reset_index()

hashes = {}
for filename, frame in {
    "test_predictions.csv": predictions,
    "per_class_metrics.csv": per_class,
    "confusion_matrix.csv": confusion,
    "group_accuracy.csv": group,
}.items():
    raw = csv_bytes(frame)
    save_once(OUT / filename, raw)
    hashes[filename] = sha(raw)

save_once(
    OUT / "test_summary.json",
    encode({
        "model": NAME,
        "protocol": "v12 Base extension of original v6 training procedure",
        "plan_sha256": plan_sha,
        "checkpoint_sha256": checkpoint_sha,
        "best_epoch": 9,
        "selected_stage": "finetuning",
        "threshold": 0.5,
        "test_images": 919,
        "test_groups": 127,
        "metrics": metrics,
        "chunks": test_chunks,
        "output_files_sha256": hashes,
        "prior_test_access": plan["prior_test_access"],
        "test_based_checkpoint_selection": False,
    })
)

print("\nCELL 60 COMPLETE | matched-v6 DINOv2-Base | test threshold=0.5")
print(pd.DataFrame([metrics]).round(6).to_string(index=False))
print("\nPER-CLASS METRICS")
print(per_class.round(6).to_string(index=False))
print("\nCONFUSION MATRIX — rows=true, columns=predicted")
print(confusion.to_string(index=False))

# ---------- 5. Update the four-model comparison without rerunning other models ----------
old_out = V6 / "test_comparison_threshold05_v1"
old_table_raw = (old_out / "three_model_test_comparison.csv").read_bytes()
old_completion = json.loads((old_out / "completion.json").read_bytes())
require(
    sha(old_table_raw) == old_completion["comparison_csv_sha256"],
    "Original comparison table hash differs."
)
old_table = pd.read_csv(io.BytesIO(old_table_raw))
require(
    len(old_table) == 3
    and set(old_table.Model) == {"DINOv2-Small", "ResNet50", "ConvNeXt-Tiny"}
    and (old_table.Threshold == 0.5).all(),
    "Original comparison table differs."
)
new_row = pd.DataFrame([{
    "Model": NAME, "Best_epoch": 9, "Threshold": 0.5, **metrics,
}])
comparison = pd.concat([old_table, new_row], ignore_index=True)
save_once(OUT / "four_model_matched_procedure_test.csv", csv_bytes(comparison))

print("\nFOUR MODELS — shared v6 training procedure | threshold=0.5")
print(comparison.round(6).to_string(index=False))
print("\nResults:", OUT)
print("No training | no threshold search | old frozen-Base results preserved separately")