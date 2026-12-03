"""Reproducible full-data benchmark; validation selects checkpoints, never test data."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
import platform
import random
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from torch import nn

from data import BASE, load_data
from models import make_model


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def metrics(y, pred):
    n = len(y)
    acc = float(accuracy_score(y, pred))
    # Wilson interval describes finite-test-set uncertainty, not training randomness.
    z = 1.959963984540054
    center = (acc + z*z/(2*n)) / (1+z*z/n)
    half = z * np.sqrt(acc*(1-acc)/n + z*z/(4*n*n)) / (1+z*z/n)
    return {
        "accuracy": acc, "macro_f1": float(f1_score(y, pred, average="macro")),
        "errors": int(np.sum(y != pred)), "wilson95": [center-half, center+half],
        "confusion_matrix": confusion_matrix(y, pred, labels=np.arange(10)).tolist(),
        "classification_report": classification_report(y, pred, output_dict=True, zero_division=0),
    }


def run_shallow(name, data, metadata):
    x, y, xv, yv, xt, yt = data
    x, xv, xt = (a.reshape(len(a), -1) for a in (x, xv, xt))
    # Fixed a priori settings: no test-set tuning and no reduced training subset.
    if name == "logistic":
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4)
    else:
        model = SVC(C=5.0, kernel="rbf", gamma="scale", cache_size=2048)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    fit_seconds = time.perf_counter()-start
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError(f"{name} did not converge; inspect settings before reporting")
    val_acc = float(model.score(xv, yv))
    model.predict(xt[:256])  # warm-up outside measured interval
    times = []
    for _ in range(3):
        start = time.perf_counter()
        pred = model.predict(xt)
        times.append(time.perf_counter()-start)
    checkpoint = BASE / "checkpoints" / f"{name}.joblib"
    joblib.dump(model, checkpoint)
    result = {
        "model": name, "seed": None, "device": "CPU", "data": metadata,
        "hyperparameters": model.get_params(), "fit_seconds": fit_seconds,
        "inference_seconds": times, "inference_median_seconds": float(np.median(times)),
        "val_accuracy": val_acc, "checkpoint_bytes": checkpoint.stat().st_size,
        "test": metrics(yt, pred),
    }
    if name == "logistic":
        result["parameter_count"] = int(model.coef_.size + model.intercept_.size)
        result["iterations"] = model.n_iter_.tolist()
    else:
        result["support_vectors"] = int(model.n_support_.sum())
        result["resolved_gamma"] = float(model._gamma)
        result["parameter_count"] = None  # support-vector representation is nonparametric
    save_json(BASE / "results" / f"{name}.json", result)
    np.savez_compressed(BASE / "results" / f"{name}_predictions.npz", y_true=yt, y_pred=pred)
    print(f"{name}: val={val_acc:.4%}, test={result['test']['accuracy']:.4%}, fit={fit_seconds:.1f}s", flush=True)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate(model, x, y, batch_size=256):
    model.eval()
    total_loss, outputs = 0.0, []
    for start in range(0, len(y), batch_size):
        logits = model(x[start:start+batch_size])
        total_loss += nn.functional.cross_entropy(logits, y[start:start+batch_size], reduction="sum").item()
        outputs.append(logits.argmax(1))
    pred = torch.cat(outputs)
    return total_loss/len(y), float((pred == y).float().mean().item()), pred.cpu().numpy()


def run_neural(name, seed, data, metadata, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device(args.device)
    model = make_model(name).to(device)
    # Entire small dataset resides on device; no image decode/data-loader bottleneck.
    x, y, xv, yv, xt, yt = [torch.from_numpy(a).to(device) for a in data]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    history, best_state, best_key, best_epoch = [], None, (-1.0, -float("inf")), 0
    synchronize(device)
    start_fit = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        start_epoch = time.perf_counter()
        model.train()
        order = torch.randperm(len(y), device=device)
        loss_sum, correct = 0.0, 0
        lr = optimizer.param_groups[0]["lr"]
        for indices in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices])
            loss = nn.functional.cross_entropy(logits, y[indices])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()*len(indices)
            correct += (logits.argmax(1) == y[indices]).sum().item()
        val_loss, val_acc, _ = evaluate(model, xv, yv, args.batch_size)
        key = (val_acc, -val_loss)
        if key > best_key:
            best_key, best_epoch = key, epoch
            best_state = copy.deepcopy(model.state_dict())
        scheduler.step()
        synchronize(device)
        history.append({"epoch": epoch, "lr": lr, "train_loss": loss_sum/len(y),
                        "train_accuracy": correct/len(y), "val_loss": val_loss,
                        "val_accuracy": val_acc, "seconds": time.perf_counter()-start_epoch})
        print(f"{name} seed={seed} epoch={epoch:02d}/{args.epochs} "
              f"train={correct/len(y):.4%} val={val_acc:.4%} "
              f"loss={val_loss:.4f} seconds={history[-1]['seconds']:.1f}", flush=True)
    synchronize(device)
    fit_seconds = time.perf_counter()-start_fit
    model.load_state_dict(best_state)
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    test_loss, _, pred = evaluate(model, xt, yt, args.batch_size)
    # Measure prediction only: same 10000 inputs, 256 batch size, 3 warmed repeats.
    times = []
    with torch.inference_mode():
        for _ in range(3):
            synchronize(device)
            start = time.perf_counter()
            output = torch.cat([model(b).argmax(1) for b in xt.split(args.batch_size)])
            synchronize(device)
            times.append(time.perf_counter()-start)
        assert np.array_equal(output.cpu().numpy(), pred)
    checkpoint = BASE / "checkpoints" / f"{name}_seed{seed}.pt"
    torch.save({"model": name, "seed": seed, "epoch": best_epoch,
                "state_dict": {k: v.cpu() for k, v in best_state.items()}}, checkpoint)
    result = {
        "model": name, "seed": seed, "device": str(device), "data": metadata,
        "hyperparameters": {"epochs": args.epochs, "batch_size": args.batch_size,
                            "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4,
                            "schedule": "cosine", "augmentation": False, "pretrained": False},
        "best_epoch": best_epoch, "val_accuracy": best_key[0],
        "fit_seconds": fit_seconds, "history": history,
        "inference_seconds": times, "inference_median_seconds": float(np.median(times)),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "checkpoint_bytes": checkpoint.stat().st_size, "peak_cuda_allocated_bytes": peak_bytes,
        "test_loss": test_loss, "test": metrics(data[-1], pred),
    }
    save_json(BASE / "results" / f"{name}_seed{seed}.json", result)
    np.savez_compressed(BASE / "results" / f"{name}_seed{seed}_predictions.npz", y_true=data[-1], y_pred=pred)
    print(f"BEST {name} seed={seed}: epoch={best_epoch}, test={result['test']['accuracy']:.4%}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=["logistic", "svm", "mlp", "cnn", "vit"],
                   default=["logistic", "svm", "mlp", "cnn", "vit"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--data-dir", type=Path)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.threads < 1:
        p.error("epochs, batch-size and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (BASE / "checkpoints").mkdir(exist_ok=True)
    (BASE / "results").mkdir(exist_ok=True)
    data, metadata = load_data(args.data_dir)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "platform": platform.platform(), "cpu": platform.processor(),
        "numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__,
        "cuda": torch.version.cuda, "threads": args.threads, "data": metadata,
        "neural_device": args.device if any(n in {"mlp", "cnn", "vit"} for n in args.models) else None,
        "shallow_device": "cpu" if any(n in {"logistic", "svm"} for n in args.models) else None,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "deterministic_algorithms": True, "arguments": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
    }
    manifest_name = "manifest_" + "_".join(args.models) + ".json"
    save_json(BASE / "results" / manifest_name, manifest)
    with threadpool_limits(limits=args.threads):
        for name in args.models:
            if name in {"logistic", "svm"}:
                run_shallow(name, data, metadata)
            else:
                for seed in args.seeds:
                    run_neural(name, seed, data, metadata, args)


if __name__ == "__main__":
    main()
