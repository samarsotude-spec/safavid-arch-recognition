# CELL 53 — standalone/resumable v6 validation reproduction + test
CELL53_SOURCE = get_ipython().history_manager.input_hist_raw[-1]

from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import gc, hashlib, importlib.util, io, json, os
import platform, random, sys, tempfile
import numpy as np
import pandas as pd
import PIL, sklearn, torch, torchvision, transformers
from PIL import ImageFile
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    confusion_matrix, precision_recall_fscore_support,
    roc_auc_score, average_precision_score,
)
from tqdm.auto import tqdm
from google.colab import drive

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/Phase2_site_seed42_v1_decodeQC1")
RUN = ROOT / "experiments/protocol_v6_multiview_finetune_seed2026"
OUT = RUN / "test_comparison_threshold05_v1"
LOCAL = Path("/content/phase2_decodeQC1_frozen_multiview")
ZIP_PATH = ROOT / "Phase2_site_seed42_v1_decodeQC1.zip"

PLAN_SHA = "9385818a580fe27ebdfcae87ef07ced9c55e746fc0eb20aaa6db4026a1a00cb9"
MODEL_ORDER = ["DINOv2-Small", "ResNet50", "ConvNeXt-Tiny"]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (
        json.dumps(
            value, sort_keys=True, indent=2,
            ensure_ascii=False, allow_nan=False
        ) + "\n"
    ).encode("utf-8")


def read_checked(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f"Hash mismatch: {path}")
    return raw


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_once(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == raw, f"Existing result differs: {path}")
        return
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".v6_eval_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def csv_bytes(frame):
    return frame.to_csv(
        index=False, lineterminator="\n"
    ).encode("utf-8-sig")


def choose_column(frame, names):
    found = [name for name in names if name in frame]
    require(len(found) == 1, f"Unexpected columns: {list(frame.columns)}")
    return found[0]


# ---------- 1. Restore and verify the saved evaluation plan ----------
plan = json.loads(read_checked(OUT / "evaluation_plan.json", PLAN_SHA))
require(
    set(plan["models"]) == set(MODEL_ORDER)
    and plan["threshold"] == 0.5,
    "Wrong comparison plan."
)

protocol = json.loads(
    read_checked(RUN / "protocol.json", plan["protocol_sha256"])
)
read_checked(
    RUN / "shared_multiview.py", plan["shared_preprocessing_sha256"]
)
read_checked(
    RUN / "shared_train_schedule.csv", plan["schedule_sha256"]
)
preflight = json.loads(
    read_checked(
        RUN / "gpu_multiview_preflight.json",
        plan["gpu_preflight_sha256"]
    )
)
require(
    preflight["signature"]["protocol_sha256"] == plan["protocol_sha256"]
    and preflight["signature"]["implementation_sha256"]
        == plan["shared_preprocessing_sha256"]
    and preflight["all_models_passed"] is True,
    "Preflight signature differs."
)

with ZipFile(ZIP_PATH) as z:
    raw = z.read("metadata/split_manifest.csv")
require(sha(raw) == plan["manifest_sha256"], "Manifest mismatch.")

manifest = pd.read_csv(
    io.BytesIO(raw), dtype=str, keep_default_na=False
)
require(
    len(manifest) == 4592 and manifest.ImageID.is_unique,
    "Wrong manifest IDs/count."
)
require(
    manifest.groupby("SplitGroup")["Split"].nunique().max() == 1,
    "Recorded group overlap."
)

parts = {}
for split, total, groups, class_counts in [
    ("val", 459, 64, {"NonSafavid": 227, "Safavid": 232}),
    ("test", 919, 127, {"NonSafavid": 454, "Safavid": 465}),
]:
    part = (
        manifest.loc[manifest.Split == split]
        .sort_values("ImageID").reset_index(drop=True)
    )
    require(
        len(part) == total
        and part.SplitGroup.nunique() == groups
        and part.Class.value_counts().to_dict() == class_counts,
        f"{split}: counts differ."
    )
    part["TrueLabel"] = part.Class.map(
        {"NonSafavid": 0, "Safavid": 1}
    ).astype(int)
    parts[split] = part


# ---------- 2. Verify all saved validation references ----------
references, model_rows = {}, {}

for name in MODEL_ORDER:
    item = plan["models"][name]
    info = item["run_info"]
    require(
        info["model"] == name
        and info["protocol_sha256"] == plan["protocol_sha256"]
        and info["implementation_sha256"]
            == plan["shared_preprocessing_sha256"]
        and info["manifest_sha256"] == plan["manifest_sha256"]
        and info["class_to_index"] == {"NonSafavid": 0, "Safavid": 1}
        and info["physical_batch_images"] == 4
        and info["views"] == 5
        and info["environment"] == plan["recorded_gpu_environment"],
        f"{name}: settings differ."
    )

    info_path = RUN / name / "run_info.json"
    require(
        json.loads(read_checked(
            info_path, plan["source_files_sha256"][str(info_path)]
        )) == info,
        f"{name}: run info changed."
    )

    pred_path = RUN / name / "best_validation_predictions.csv"
    frame = pd.read_csv(
        io.BytesIO(read_checked(
            pred_path, plan["source_files_sha256"][str(pred_path)]
        )),
        dtype={"ImageID": str},
    )
    require(
        len(frame) == 459
        and frame.ImageID.is_unique
        and set(frame.ImageID) == set(parts["val"].ImageID),
        f"{name}: validation IDs differ."
    )

    # Preserve the recorded validation order and batch boundaries.
    rows = (
        parts["val"].set_index("ImageID")
        .loc[frame.ImageID].reset_index()
    )
    truth = pd.to_numeric(
        frame[choose_column(frame, ["TrueLabel", "y_true"])],
        errors="raise"
    ).to_numpy()
    pred = pd.to_numeric(
        frame[choose_column(frame, ["PredictedLabel", "y_pred"])],
        errors="raise"
    ).to_numpy()
    score = pd.to_numeric(
        frame[choose_column(frame, ["SafavidScore", "Safavid_score"])],
        errors="raise"
    ).to_numpy(dtype=float)

    require(
        np.array_equal(truth, rows.TrueLabel)
        and np.array_equal(frame.SplitGroup, rows.SplitGroup),
        f"{name}: validation metadata differs."
    )
    require(
        np.isfinite(score).all()
        and ((score >= 0) & (score <= 1)).all()
        and np.array_equal(pred, (score > 0.5).astype(int)),
        f"{name}: invalid validation predictions."
    )
    references[name] = {
        "scores": score,
        "predictions": pred.astype(int),
    }
    model_rows[name] = {"val": rows, "test": parts["test"]}


execution = {
    "plan_sha256": PLAN_SHA,
    "source_sha256": sha(CELL53_SOURCE.encode("utf-8")),
    "models": MODEL_ORDER,
    "threshold": 0.5,
    "batch_images": 4,
    "chunk_images": 64,
    "precision": "FP32; AMP off; TF32 off",
    "validation_score_atol": 1e-6,
    "validation_score_rtol": 1e-5,
    "require_identical_validation_labels": True,
    "resume": "reuse verified prediction chunks; no repeated completed inference",
    "training": False,
    "test_based_selection": False,
    "prior_test_access": plan["prior_test_access"],
}
execution_raw = encode(execution)
execution_sha = sha(execution_raw)
save_once(OUT / "evaluation_execution.json", execution_raw)
save_once(
    OUT / "evaluation_cell.py", CELL53_SOURCE.encode("utf-8")
)

spec = importlib.util.spec_from_file_location(
    "phase2_v6_test_shared", RUN / "shared_multiview.py"
)
shared = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = shared
spec.loader.exec_module(shared)
ImageFile.LOAD_TRUNCATED_IMAGES = False


# ---------- 3. Resumable prediction chunks ----------
def jobs_for(name, split):
    rows = model_rows[name][split]
    return [
        (
            OUT / name / "prediction_chunks" / f"{split}_{start:05d}.npz",
            rows.iloc[start:start + 64].copy(),
        )
        for start in range(0, len(rows), 64)
    ]


def load_chunk(path, rows, name):
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        require(
            str(a["execution_sha256"].item()) == execution_sha
            and str(a["model"].item()) == name
            and str(a["checkpoint_sha256"].item())
                == plan["models"][name]["checkpoint_sha256"],
            f"Wrong chunk provenance: {path}"
        )
        require(
            np.array_equal(a["ImageID"], rows.ImageID.to_numpy())
            and np.array_equal(a["TrueLabel"], rows.TrueLabel.to_numpy()),
            f"Wrong chunk IDs/labels: {path}"
        )
        scores = a["scores"].copy()
        require(
            scores.shape == (len(rows),)
            and scores.dtype == np.float32
            and np.isfinite(scores).all()
            and ((scores >= 0) & (scores <= 1)).all(),
            f"Invalid scores: {path}"
        )
        require(
            sha(scores.tobytes()) == str(a["scores_sha256"].item()),
            f"Corrupt scores: {path}"
        )
    return scores, sha(raw)


class Views(Dataset):
    def __init__(self, rows):
        self.rows = rows.to_dict("records")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            x = shared.load_tensor(
                LOCAL / r["ArchivePath"], protocol, augmentation=None
            )
            require(
                x.shape == (5, 3, 224, 224)
                and x.dtype == torch.float32
                and bool(torch.isfinite(x).all()),
                "Invalid decoded views"
            )
            return x, r["ImageID"]
        except Exception as e:
            raise RuntimeError(
                f"ImageID={r['ImageID']} | decode/views | {e}"
            ) from e


def infer_missing(model, name, split, missing):
    if not missing:
        return

    records = [
        r for _, rows in missing for r in rows.to_dict("records")
    ]
    with ZipFile(ZIP_PATH) as z:
        for r in tqdm(
            records, desc=f"{name} {split}: image SHA", unit="img"
        ):
            try:
                rel = PurePosixPath(r["ArchivePath"])
                require(
                    not rel.is_absolute() and ".." not in rel.parts,
                    "Unsafe image path"
                )
                path = LOCAL.joinpath(*rel.parts)
                require(
                    path.resolve().is_relative_to(LOCAL.resolve()),
                    "Unsafe local path"
                )
                raw = (
                    path.read_bytes() if path.exists()
                    else z.read(r["ArchivePath"])
                )
                require(
                    sha(raw) == r["WorkingSHA256"].strip().lower(),
                    "Image SHA mismatch"
                )
                if not path.exists():
                    save_once(path, raw)
            except Exception as e:
                raise RuntimeError(
                    f"ImageID={r['ImageID']} | {e}"
                ) from e

    with tqdm(
        total=len(records),
        desc=f"{name} {split}: inference",
        unit="img",
    ) as bar:
        for path, rows in missing:
            loader = DataLoader(
                Views(rows), batch_size=4, shuffle=False,
                num_workers=2, pin_memory=True,
            )
            blocks, ids_seen = [], []
            with torch.inference_mode(), torch.autocast(
                device_type="cuda", enabled=False
            ):
                for x, ids in loader:
                    x = x.cuda(non_blocking=True)
                    logits = model(x)
                    require(
                        logits.shape == (len(ids), 2)
                        and logits.dtype == torch.float32
                        and bool(torch.isfinite(logits).all()),
                        f"Invalid logits: {list(ids)}"
                    )
                    blocks.append(
                        logits.softmax(1)[:, 1].cpu().numpy().copy()
                    )
                    ids_seen.extend(ids)
                    bar.update(len(ids))
                    del x, logits

            require(
                ids_seen == rows.ImageID.tolist(),
                "Inference order differs."
            )
            scores = np.concatenate(blocks)
            buf = io.BytesIO()
            np.savez_compressed(
                buf,
                scores=scores,
                ImageID=np.asarray(ids_seen),
                TrueLabel=rows.TrueLabel.to_numpy(dtype=np.int64),
                model=np.asarray(name),
                execution_sha256=np.asarray(execution_sha),
                checkpoint_sha256=np.asarray(
                    plan["models"][name]["checkpoint_sha256"]
                ),
                scores_sha256=np.asarray(sha(scores.tobytes())),
            )
            save_once(path, buf.getvalue())
            load_chunk(path, rows, name)


def collect(name, split):
    blocks, entries = [], []
    for path, rows in jobs_for(name, split):
        scores, checksum = load_chunk(path, rows, name)
        blocks.append(scores)
        entries.append({
            "file": str(path.relative_to(OUT)),
            "images": len(rows),
            "sha256": checksum,
        })
    return np.concatenate(blocks), entries


def get_metrics(rows, scores):
    y = rows.TrueLabel.to_numpy(dtype=np.int64)
    p = (scores > 0.5).astype(int)
    g = pd.DataFrame({
        "SplitGroup": rows.SplitGroup,
        "correct": p == y,
    })
    return {
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "macro_F1": float(f1_score(
            y, p, labels=[0, 1], average="macro", zero_division=0
        )),
        "mean_group_accuracy": float(
            g.groupby("SplitGroup")["correct"].mean().mean()
        ),
        "ROC_AUC": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "correct_images": int((y == p).sum()),
    }


# ---------- 4. Reproduce validation, then evaluate test ----------
all_metrics = []

for name in MODEL_ORDER:
    item = plan["models"][name]
    folder = OUT / name
    missing_by_split = {}

    for split in ["val", "test"]:
        missing = []
        jobs = jobs_for(name, split)
        for path, rows in jobs:
            if path.exists():
                load_chunk(path, rows, name)
            else:
                missing.append((path, rows))
        missing_by_split[split] = missing
        print(
            f"{name} | {split} chunks cached: "
            f"{len(jobs) - len(missing)}/{len(jobs)}"
        )

    model = None
    try:
        if any(missing_by_split.values()):
            require(
                torch.cuda.is_available(),
                "به T4 وصل شو و همین سلول را دوباره اجرا کن؛ "
                "بخش‌های کامل‌شده حفظ می‌شوند."
            )
            current = {
                "gpu": torch.cuda.get_device_name(0),
                "Python": platform.python_version(),
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "transformers": transformers.__version__,
                "Pillow": PIL.__version__,
                "numpy": np.__version__,
                "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                "precision": "FP32; AMP off; TF32 off",
            }
            expected_env = item["run_info"]["environment"]
            differences = {
                k: [expected_env.get(k), v]
                for k, v in current.items()
                if expected_env.get(k) != v
            }
            require(
                not differences,
                f"Environment differs; send output: {differences}"
            )
            require(
                sklearn.__version__ == item["run_info"]["sklearn"],
                "scikit-learn version differs."
            )
            save_once(
                folder / "inference_environment.json",
                encode(dict(
                    current,
                    execution_sha256=execution_sha,
                    sklearn=sklearn.__version__,
                )),
            )

            checkpoint = Path(item["checkpoint"])
            require(
                checkpoint.resolve()
                == (
                    RUN / name
                    / f"best_epoch_{item['best_epoch']:02d}.pt"
                ).resolve(),
                "Wrong checkpoint path."
            )
            require(
                file_sha(checkpoint) == item["checkpoint_sha256"],
                "Checkpoint bytes changed."
            )
            state = torch.load(
                checkpoint, map_location="cpu", weights_only=False
            )
            require(
                state["run_info"] == item["run_info"]
                and state["epoch"] == item["best_epoch"],
                "Checkpoint metadata differs."
            )
            require(
                np.isclose(
                    state["val_macro_f1"],
                    item["validation_metrics"]["macro_F1"],
                    atol=1e-9, rtol=0,
                ),
                "Checkpoint validation metric differs."
            )

            random.seed(2026)
            np.random.seed(2026)
            torch.manual_seed(2026)
            torch.cuda.manual_seed_all(2026)
            torch.use_deterministic_algorithms(False)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.set_float32_matmul_precision("highest")
            gc.collect()
            torch.cuda.empty_cache()

            model = shared.MultiViewClassifier(name, protocol).float()
            model.load_state_dict(
                state[item["state_dict_key"]], strict=True
            )
            del state
            model.requires_grad_(False)
            model = model.cuda().eval()

        infer_missing(model, name, "val", missing_by_split["val"])
        val_scores, val_entries = collect(name, "val")
        ref = references[name]

        require(
            np.array_equal(
                (val_scores > 0.5).astype(int), ref["predictions"]
            ),
            f"{name}: validation predicted labels differ; test stopped."
        )
        require(
            np.allclose(
                val_scores, ref["scores"], atol=1e-6, rtol=1e-5
            ),
            f"{name}: validation scores differ; test stopped."
        )

        vm = get_metrics(model_rows[name]["val"], val_scores)
        for key, value in item["validation_metrics"].items():
            require(
                np.isclose(vm[key], value, atol=1e-9, rtol=0),
                f"{name}: validation metric differs: {key}"
            )
        val_check = {
            "execution_sha256": execution_sha,
            "model": name,
            "images": 459,
            "identical_labels": True,
            "maximum_score_difference": float(
                np.max(abs(val_scores - ref["scores"]))
            ),
            "metrics": vm,
            "chunks": val_entries,
        }
        save_once(
            folder / "validation_reproduction.json", encode(val_check)
        )
        print(
            f"VALIDATION VERIFIED | {name} | 459 labels matched "
            f"| macro-F1={vm['macro_F1']:.6f}"
        )

        # Test inference starts only after this model passes validation.
        infer_missing(model, name, "test", missing_by_split["test"])
        scores, test_entries = collect(name, "test")
        rows = model_rows[name]["test"]
        y = rows.TrueLabel.to_numpy(dtype=np.int64)
        p = (scores > 0.5).astype(int)
        metrics = get_metrics(rows, scores)

        cm = confusion_matrix(y, p, labels=[0, 1])
        precision, recall, f1, support = precision_recall_fscore_support(
            y, p, labels=[0, 1], zero_division=0
        )

        predictions = rows[
            ["ImageID", "Class", "SplitGroup", "ArchivePath", "TrueLabel"]
        ].copy()
        predictions["PredictedLabel"] = p
        predictions["SafavidScore"] = scores

        per_class = pd.DataFrame({
            "Class": ["NonSafavid", "Safavid"],
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Support": support,
        })
        confusion = pd.DataFrame({
            "True_class": ["NonSafavid", "Safavid"],
            "Pred_NonSafavid": cm[:, 0],
            "Pred_Safavid": cm[:, 1],
        })
        group = (
            pd.DataFrame({
                "SplitGroup": rows.SplitGroup,
                "correct": p == y,
            })
            .groupby("SplitGroup")
            .agg(Images=("correct", "size"), Accuracy=("correct", "mean"))
            .reset_index()
        )

        files = {}
        for filename, frame in {
            "test_predictions.csv": predictions,
            "per_class_metrics.csv": per_class,
            "confusion_matrix.csv": confusion,
            "group_accuracy.csv": group,
        }.items():
            raw = csv_bytes(frame)
            save_once(folder / filename, raw)
            files[filename] = sha(raw)

        environment_raw = (
            folder / "inference_environment.json"
        ).read_bytes()
        require(
            json.loads(environment_raw)["execution_sha256"]
            == execution_sha,
            "Wrong cached environment."
        )

        result = {
            "model": name,
            "plan_sha256": PLAN_SHA,
            "execution_sha256": execution_sha,
            "checkpoint_sha256": item["checkpoint_sha256"],
            "best_epoch": item["best_epoch"],
            "selected_stage": item["best_stage_from_registered_schedule"],
            "threshold": 0.5,
            "test_images": 919,
            "test_groups": 127,
            "metrics": metrics,
            "chunks": test_entries,
            "output_files_sha256": files,
            "environment_sha256": sha(environment_raw),
            "validation_reproduction_sha256": sha(encode(val_check)),
            "prior_test_access": plan["prior_test_access"],
            "test_based_selection": False,
        }
        save_once(folder / "test_summary.json", encode(result))
        all_metrics.append(dict(
            Model=name,
            Best_epoch=item["best_epoch"],
            Threshold=0.5,
            **metrics,
        ))

        print(
            f"\nMODEL TEST COMPLETE | {name} "
            f"| Accuracy={metrics['accuracy']:.6f} "
            f"| macro-F1={metrics['macro_F1']:.6f}"
        )
        print(per_class.round(6).to_string(index=False))
        print(confusion.to_string(index=False))

    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------- 5. Save the complete comparison ----------
table = pd.DataFrame(all_metrics)
save_once(OUT / "three_model_test_comparison.csv", csv_bytes(table))
save_once(
    OUT / "completion.json",
    encode({
        "plan_sha256": PLAN_SHA,
        "execution_sha256": execution_sha,
        "all_three_models_complete": True,
        "comparison_csv_sha256": sha(csv_bytes(table)),
        "training_performed": False,
        "threshold_search": False,
        "HOG_evaluated": False,
    }),
)

print("\nCELL 53 COMPLETE | three v6 deep models | fixed threshold 0.5")
print(table.round(6).to_string(index=False))
print("Results:", OUT)
print("No training | all three results saved | HOG baseline remains pending")