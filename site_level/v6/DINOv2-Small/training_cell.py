# سلول ۳۰ — DINOv2: آموزش چندنمایی و fine-tuning طبق پروتکل v6
# مستقل از متغیرهای سلول‌های قبلی؛ بدون دسترسی به تصاویر test

import csv
import gc
import hashlib
import importlib.util
import io
import json
import os
import platform
import random
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import PIL
import sklearn
import torch
import torchvision
import transformers
from google.colab import drive
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_recall_fscore_support,
)
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

# ثبت کد واقعی همین سلول برای بازتولید اجرا
CELL30_SOURCE = get_ipython().history_manager.input_hist_raw[-1]

for _name in (
    "model", "encoder", "encoder_gpu", "encoder_cpu",
    "optimizer", "images", "labels", "logits", "loss"
):
    globals().pop(_name, None)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


class Phase2MultiViewDataset(Dataset):
    def __init__(self, rows, root, protocol, reader, entries=None):
        self.rows = rows
        self.root = root
        self.protocol = protocol
        self.reader = reader
        self.entries = entries

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_id = row["ImageID"]
        entry = None if self.entries is None else self.entries[index]
        try:
            if entry is not None and entry["ImageID"] != image_id:
                raise ValueError("Augmentation/ImageID mismatch")
            tensor = self.reader(
                self.root / row["ArchivePath"], self.protocol, entry
            )
            if (
                tensor.shape != (5, 3, 224, 224)
                or tensor.dtype != torch.float32
                or not torch.isfinite(tensor).all().item()
            ):
                raise ValueError("Invalid input tensor")
            label = self.protocol["dataset"]["class_to_index"][row["Class"]]
            return tensor, label, image_id
        except Exception as exc:
            raise RuntimeError(f"ImageID={image_id} | {exc}") from exc


def run_cell30():
    NAME = "DINOv2-Small"
    RUN = Path(
        "/content/drive/MyDrive/Phase2_site_seed42_v1_decodeQC1/"
        "experiments/protocol_v6_multiview_finetune_seed2026"
    )
    EXPECTED_PROTOCOL = (
        "01deeed892c387d5b4f299c5469cbf03883bcece2a705fcc888e96892643390f"
    )
    EXPECTED_IMPLEMENTATION = (
        "c83900562331d2c66183dab2e7990b143d7fe193c0306043026e759ececb7bfb"
    )

    def require(condition, message):
        if not condition:
            raise RuntimeError(message)

    def digest(raw):
        return hashlib.sha256(raw).hexdigest()

    def encode_json(value):
        return (
            json.dumps(value, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8")

    def atomic_write(path, writer):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            writer(temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def save_bytes(path, raw, immutable=False):
        if immutable and path.exists():
            require(path.read_bytes() == raw,
                    f"فایل متفاوت موجود است؛ بازنویسی نشد: {path}")
            return
        atomic_write(path, lambda p: p.write_bytes(raw))

    def save_pt(path, obj):
        atomic_write(path, lambda p: torch.save(obj, p))

    def save_csv(path, rows):
        if not rows:
            return
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(
            buffer, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
        save_bytes(path, buffer.getvalue().encode("utf-8"))

    require(torch.cuda.is_available(), "GPU در دسترس نیست؛ T4 را فعال کن.")
    gpu = torch.cuda.get_device_name(0)
    require("T4" in gpu, f"GPU فعلی {gpu} است؛ انتظار T4 داریم.")

    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")

    protocol_bytes = (RUN / "protocol.json").read_bytes()
    require(digest(protocol_bytes) == EXPECTED_PROTOCOL,
            "هش پروتکل با سلول ۲۸ تطبیق ندارد.")
    protocol = json.loads(protocol_bytes)
    cfg = protocol["training"]
    seed = cfg["seed"]

    module_path = RUN / "shared_multiview.py"
    require(
        digest(module_path.read_bytes()) == EXPECTED_IMPLEMENTATION,
        "کد مشترک با نسخهٔ تأییدشدهٔ سلول ۲۹ تطبیق ندارد."
    )
    preflight = json.loads((RUN / "gpu_multiview_preflight.json").read_bytes())
    require(
        preflight["all_models_passed"] is True
        and preflight["signature"]["protocol_sha256"] == EXPECTED_PROTOCOL
        and preflight["signature"]["implementation_sha256"] ==
            EXPECTED_IMPLEMENTATION
        and set(preflight["results"]) == set(protocol["models"])
        and all(v["passed"] for v in preflight["results"].values()),
        "گزارش کنترل GPU برای هر سه مدل معتبر نیست."
    )

    environment = {
        "gpu": gpu,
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
    expected_environment = preflight["signature"]["environment"]
    differences = {
        key: {"expected": value, "actual": environment.get(key)}
        for key, value in expected_environment.items()
        if environment.get(key) != value
    }
    require(
        not differences,
        "محیط با کنترل سلول ۲۹ متفاوت است:\n" +
        json.dumps(differences, ensure_ascii=False, indent=2)
    )

    specification = importlib.util.spec_from_file_location(
        "phase2_v6_training_shared", module_path
    )
    shared = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = shared
    specification.loader.exec_module(shared)

    schedule_bytes = (
        RUN / protocol["augmentation"]["schedule_file"]
    ).read_bytes()
    require(
        digest(schedule_bytes) ==
        protocol["augmentation"]["schedule_sha256"],
        "هش schedule تطبیق ندارد."
    )
    schedule = defaultdict(list)
    for row in csv.DictReader(io.StringIO(schedule_bytes.decode("utf-8-sig"))):
        schedule[int(row["epoch"])].append(row)

    # فقط مانیفست خوانده می‌شود؛ تصاویر test استفاده نمی‌شوند.
    data_cfg = protocol["dataset"]
    with ZipFile(data_cfg["zip_path"]) as archive:
        manifest_bytes = archive.read(data_cfg["manifest_path"])
    require(digest(manifest_bytes) == data_cfg["manifest_sha256"],
            "مانیفست دیتاست تطبیق ندارد.")

    records = list(csv.DictReader(
        io.StringIO(manifest_bytes.decode("utf-8-sig"))
    ))
    active = [r for r in records if r["Split"] in ("train", "val")]
    by_id = {r["ImageID"]: r for r in active}
    train_ids = {r["ImageID"] for r in active if r["Split"] == "train"}
    val_rows = [r for r in active if r["Split"] == "val"]
    val_ids = [r["ImageID"] for r in val_rows]
    class_map = data_cfg["class_to_index"]

    require(
        len(active) == len(by_id) == 3673
        and len(train_ids) == 3214 and len(val_ids) == 459
        and class_map == {"NonSafavid": 0, "Safavid": 1},
        "شمارش یا قرارداد برچسب‌ها نامعتبر است."
    )
    for epoch in range(1, cfg["max_total_epochs"] + 1):
        entries = schedule[epoch]
        require(
            len(entries) == 3214
            and {r["ImageID"] for r in entries} == train_ids
            and all(int(r["position"]) == i
                    for i, r in enumerate(entries, 1)),
            f"schedule ایپاک {epoch} نامعتبر است."
        )

    require(
        "def run_cell30" in CELL30_SOURCE,
        "کد سلول از تاریخچه دریافت نشد؛ همین سلول را مستقیماً اجرا کن."
    )
    cell_bytes = CELL30_SOURCE.encode("utf-8")
    model_dir = RUN / NAME
    model_dir.mkdir(parents=True, exist_ok=True)

    run_info = {
        "model": NAME,
        "protocol_sha256": EXPECTED_PROTOCOL,
        "implementation_sha256": EXPECTED_IMPLEMENTATION,
        "training_cell_sha256": digest(cell_bytes),
        "manifest_sha256": data_cfg["manifest_sha256"],
        "schedule_sha256": digest(schedule_bytes),
        "pretrained": protocol["models"][NAME],
        "environment": environment,
        "sklearn": sklearn.__version__,
        "seed": seed,
        "views": 5,
        "physical_batch_images": 4,
        "effective_batch_images": 32,
        "class_to_index": class_map,
    }
    save_bytes(
        model_dir / "run_info.json", encode_json(run_info), immutable=True
    )
    save_bytes(
        model_dir / "training_cell.py", cell_bytes, immutable=True
    )

    def metrics_from_predictions(predictions):
        truth = [r["y_true"] for r in predictions]
        predicted = [r["y_pred"] for r in predictions]
        totals, correct = Counter(), Counter()
        for row in predictions:
            group = row["SplitGroup"]
            totals[group] += 1
            correct[group] += int(row["y_true"] == row["y_pred"])
        return {
            "accuracy": float(accuracy_score(truth, predicted)),
            "balanced_accuracy": float(
                balanced_accuracy_score(truth, predicted)
            ),
            "macro_F1": float(f1_score(
                truth, predicted, labels=[0, 1],
                average="macro", zero_division=0
            )),
            "mean_group_accuracy": float(np.mean([
                correct[group] / totals[group] for group in totals
            ])),
        }

    def finish(history, best_epoch, best_f1):
        best_path = model_dir / f"best_epoch_{best_epoch:02d}.pt"
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        require(
            best["run_info"] == run_info and best["epoch"] == best_epoch,
            "بهترین checkpoint با اجرای فعلی تطبیق ندارد."
        )
        predictions = best["val_predictions"]
        require(
            [r["ImageID"] for r in predictions] == val_ids,
            "شناسه‌های پیش‌بینی بهترین checkpoint نامعتبر است."
        )
        metrics = metrics_from_predictions(predictions)
        require(abs(metrics["macro_F1"] - best_f1) < 1e-12,
                "معیار بهترین checkpoint تطبیق ندارد.")

        save_csv(model_dir / "history.csv", history)
        save_csv(model_dir / "best_validation_predictions.csv", predictions)

        truth = [r["y_true"] for r in predictions]
        predicted = [r["y_pred"] for r in predictions]
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, predicted, labels=[0, 1], zero_division=0
        )
        names = ["NonSafavid", "Safavid"]
        save_csv(model_dir / "best_validation_per_class.csv", [
            {
                "Class": name, "Precision": float(precision[i]),
                "Recall": float(recall[i]), "F1": float(f1[i]),
                "Support": int(support[i]),
            }
            for i, name in enumerate(names)
        ])
        matrix = confusion_matrix(truth, predicted, labels=[0, 1])
        save_csv(model_dir / "best_validation_confusion.csv", [
            {
                "True_class": names[i],
                "Pred_NonSafavid": int(matrix[i, 0]),
                "Pred_Safavid": int(matrix[i, 1]),
            }
            for i in range(2)
        ])
        save_bytes(model_dir / "summary.json", encode_json({
            "run_info": run_info,
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "best_stage": "head_only" if best_epoch <= 3 else "finetuning",
            "best_validation_metrics": metrics,
            "best_checkpoint": str(best_path),
            "test_evaluated": False,
        }))
        del best

        print(f"\nCELL 30 COMPLETE | {NAME} | multiview fine-tuning")
        print("Completed epochs:", len(history))
        print("Best epoch:", best_epoch)
        print(f"Validation accuracy: {metrics['accuracy']:.6f}")
        print(f"Validation macro-F1: {metrics['macro_F1']:.6f}")
        print(f"Mean group accuracy: {metrics['mean_group_accuracy']:.6f}")
        print("Best checkpoint:", best_path)
        print("Results folder:", model_dir)
        print("Test NOT evaluated")

    last_path = model_dir / "last_checkpoint.pt"
    state = None
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        require(state["run_info"] == run_info,
                "checkpoint به این اجرا تعلق ندارد.")
        require(
            state["epoch"] == len(state["history"]),
            "تعداد ایپاک‌ها در checkpoint ناسازگار است."
        )
        if (
            state["epoch"] >= cfg["max_total_epochs"]
            or (
                state["epoch"] >= 4
                and state["stale_epochs"] >= cfg["early_stopping_patience"]
            )
        ):
            print("Completed run found; no retraining.")
            finish(
                state["history"], state["best_epoch"], state["best_f1"]
            )
            return

    local_root = Path("/content") / data_cfg["version"]
    with ZipFile(data_cfg["zip_path"]) as archive:
        for row in tqdm(active, desc="Check local train + val", unit="img"):
            image_id = row["ImageID"]
            relative = Path(row["ArchivePath"])
            require(
                not relative.is_absolute() and ".." not in relative.parts,
                f"ImageID={image_id} | ArchivePath نامعتبر"
            )
            path = local_root / relative
            expected = row["WorkingSHA256"].lower()
            try:
                if path.is_file() and digest(path.read_bytes()) == expected:
                    continue
                raw = archive.read(row["ArchivePath"])
                require(digest(raw) == expected, "WorkingSHA256 mismatch")
                save_bytes(path, raw)
            except Exception as exc:
                raise RuntimeError(f"ImageID={image_id} | {exc}") from exc

    def make_loader(rows, epoch, entries=None):
        dataset = Phase2MultiViewDataset(
            rows, local_root, protocol, shared.load_tensor, entries
        )
        return DataLoader(
            dataset, batch_size=cfg["physical_batch_images"],
            shuffle=False, drop_last=False,
            num_workers=2, pin_memory=True,
            generator=torch.Generator().manual_seed(seed + epoch),
        )

    val_loader = make_loader(val_rows, epoch=0)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    model = shared.MultiViewClassifier(NAME, protocol).cuda()
    optimizer = shared.make_optimizer(model, protocol)
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    history = []
    completed_epoch, best_epoch = 0, 0
    best_f1, stale_epochs = -1.0, 0

    def capture_rng():
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
        }

    if state is not None:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        completed_epoch = state["epoch"]
        best_epoch, best_f1 = state["best_epoch"], state["best_f1"]
        stale_epochs = state["stale_epochs"]
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        torch.cuda.set_rng_state(state["rng"]["cuda"])
        del state
        print(
            f"Resume | completed epochs={completed_epoch} | "
            f"best epoch={best_epoch}", flush=True
        )
    else:
        print(
            f"Starting {NAME} | 5 views | 4 images × accumulation 8",
            flush=True
        )

    @torch.inference_mode()
    def validate():
        model.eval()
        predictions = []
        total_loss = 0.0

        for images, labels, ids in tqdm(
            val_loader, desc="Validation", unit="batch", leave=False
        ):
            images = images.cuda(non_blocking=True)
            targets = labels.cuda(non_blocking=True)
            logits = model(images)
            require(torch.isfinite(logits).all().item(),
                    f"Validation logits نامعتبر: {list(ids)}")
            total_loss += criterion(logits, targets).item()
            predicted = logits.argmax(1).cpu().tolist()
            scores = logits.softmax(1)[:, 1].cpu().tolist()

            for image_id, true, pred, score in zip(
                ids, labels.tolist(), predicted, scores
            ):
                row = by_id[image_id]
                require(true == class_map[row["Class"]],
                        f"ImageID={image_id} | برچسب validation نامعتبر")
                predictions.append({
                    "ImageID": image_id,
                    "SplitGroup": row["SplitGroup"],
                    "y_true": true, "y_pred": pred,
                    "Safavid_score": score,
                })

        require([r["ImageID"] for r in predictions] == val_ids,
                "ترتیب پیش‌بینی‌های validation تطبیق ندارد.")
        metrics = metrics_from_predictions(predictions)
        metrics["loss"] = total_loss / len(predictions)
        require(np.isfinite(list(metrics.values())).all(),
                "معیار validation نامعتبر است.")
        return metrics, predictions

    for epoch in range(completed_epoch + 1, cfg["max_total_epochs"] + 1):
        finetune = epoch >= 4
        stage = "finetuning" if finetune else "head_only"

        if epoch == 4:
            stale_epochs = 0
        if finetune and stale_epochs >= cfg["early_stopping_patience"]:
            break

        model.set_stage(finetune=finetune)
        require(not model.backbone.training,
                "بدنه باید طبق پروتکل در حالت eval باشد.")
        require(
            all(p.requires_grad == finetune
                for p in model.backbone.parameters()),
            "وضعیت قابل‌آموزش‌بودن بدنه نامعتبر است."
        )

        entries = schedule[epoch]
        rows = [by_id[r["ImageID"]] for r in entries]
        loader = make_loader(rows, epoch=epoch, entries=entries)

        seen = updates = correct = window_seen = 0
        loss_sum = 0.0
        observed_ids = []
        window_target = 0

        progress = tqdm(
            loader, desc=f"Epoch {epoch:02d} | {stage}", unit="batch"
        )
        for images, labels, ids in progress:
            if window_seen == 0:
                window_target = min(
                    cfg["effective_batch_images"], len(rows) - seen
                )
                optimizer.zero_grad(set_to_none=True)

            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
            count = labels.numel()

            logits = model(images)
            summed_loss = criterion(logits, labels)
            require(
                torch.isfinite(summed_loss).item(),
                f"Epoch={epoch} | loss نامعتبر | IDs={list(ids)}"
            )

            # هر عکس یک سهم دارد؛ بر ۵ نما یا تعداد microbatch تقسیم نمی‌شود.
            (summed_loss / window_target).backward()

            seen += count
            window_seen += count
            loss_sum += summed_loss.detach().item()
            correct += (logits.detach().argmax(1) == labels).sum().item()
            observed_ids.extend(ids)

            require(window_seen <= window_target,
                    "پنجرهٔ accumulation از اندازهٔ مجاز عبور کرد.")

            if window_seen == window_target:
                # کنترل گرادیان‌ها پیش از هر به‌روزرسانی؛ بدون gradient clipping
                finite_flags = [
                    torch.isfinite(p.grad).all()
                    for p in model.parameters() if p.grad is not None
                ]
                require(
                    bool(finite_flags)
                    and torch.stack(finite_flags).all().item(),
                    f"Epoch={epoch} | گرادیان نامعتبر"
                )
                optimizer.step()
                updates += 1
                window_seen = 0

            if updates and updates % 10 == 0 and window_seen == 0:
                progress.set_postfix(
                    loss=f"{loss_sum / seen:.4f}",
                    updates=updates,
                )
            del images, labels, logits, summed_loss

        require(
            seen == 3214 and updates == 101 and window_seen == 0
            and observed_ids == [r["ImageID"] for r in entries],
            f"Epoch={epoch} | شمارش یا ترتیب آموزش نامعتبر است."
        )
        optimizer.zero_grad(set_to_none=True)
        metrics, predictions = validate()

        improved = metrics["macro_F1"] > best_f1
        if improved:
            best_f1 = metrics["macro_F1"]
            best_epoch = epoch
            stale_epochs = 0
        elif finetune:
            stale_epochs += 1

        history.append({
            "epoch": epoch,
            "stage": stage,
            "train_loss": loss_sum / seen,
            "train_accuracy": correct / seen,
            "val_loss": metrics["loss"],
            "val_accuracy": metrics["accuracy"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_macro_f1": metrics["macro_F1"],
            "val_mean_group_accuracy": metrics["mean_group_accuracy"],
            "optimizer_updates": updates,
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"],
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
        })

        if improved:
            save_pt(model_dir / f"best_epoch_{epoch:02d}.pt", {
                "run_info": run_info,
                "epoch": epoch,
                "stage": stage,
                "val_macro_f1": best_f1,
                "model": model.state_dict(),
                "val_predictions": predictions,
            })

        # checkpoint آخر پس از تکمیل کامل epoch ثبت می‌شود.
        save_pt(last_path, {
            "run_info": run_info,
            "epoch": epoch,
            "stage": stage,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best_epoch": best_epoch,
            "best_f1": best_f1,
            "stale_epochs": stale_epochs,
            "rng": capture_rng(),
        })
        save_csv(model_dir / "history.csv", history)
        save_csv(
            model_dir / f"validation_epoch_{epoch:02d}.csv", predictions
        )
        if improved:
            save_csv(
                model_dir / "best_validation_predictions.csv", predictions
            )

        patience_text = (
            f"{stale_epochs}/{cfg['early_stopping_patience']}"
            if finetune else "warm-up"
        )
        print(
            f"Epoch {epoch:02d} | {stage} | "
            f"train loss={loss_sum/seen:.4f} | "
            f"val loss={metrics['loss']:.4f} | "
            f"val acc={metrics['accuracy']:.4f} | "
            f"val macro-F1={metrics['macro_F1']:.4f} | "
            f"best={best_epoch:02d} | patience={patience_text}",
            flush=True
        )

        if finetune and stale_epochs >= cfg["early_stopping_patience"]:
            break

    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    finish(history, best_epoch, best_f1)

run_cell30()