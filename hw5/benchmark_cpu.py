"""Time all five fitted seed-42 classifiers on CPU using identical input batches."""

import argparse
import json
import time

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from data import BASE, load_data
from models import make_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir")
    args = p.parse_args()
    torch.set_num_threads(8)
    data, _ = load_data(args.data_dir)
    xt = data[-2]
    timings = {}
    with threadpool_limits(limits=8), torch.inference_mode():
        for name in ["logistic", "svm", "mlp", "cnn", "vit"]:
            if name in {"logistic", "svm"}:
                model = joblib.load(BASE / "checkpoints" / f"{name}.joblib")
                x = xt.reshape(len(xt), -1)

                def predict():
                    return np.concatenate([model.predict(x[i:i+256]) for i in range(0, len(x), 256)])

                stem = name
            else:
                model = make_model(name)
                state = torch.load(BASE / "checkpoints" / f"{name}_seed42.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(state["state_dict"])
                model.eval()
                x = torch.from_numpy(xt)

                def predict():
                    return torch.cat([model(b).argmax(1) for b in x.split(256)]).numpy()

                stem = f"{name}_seed42"
            predict()
            samples = []
            for _ in range(3):
                start = time.perf_counter()
                pred = predict()
                samples.append(time.perf_counter()-start)
            expected = np.load(BASE / "results" / f"{stem}_predictions.npz")["y_pred"]
            if not np.array_equal(expected, pred):
                raise RuntimeError(f"CPU checkpoint predictions differ from saved predictions: {name}")
            timings[name] = {"seconds": samples, "median_seconds": float(np.median(samples)),
                             "threads": 8, "batch_size": 256, "n_test": len(xt)}
            print(name, timings[name], flush=True)
    (BASE / "results/cpu_inference.json").write_text(json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    main()
