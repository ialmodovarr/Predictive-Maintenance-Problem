"""Inference uses saved preprocessing without refitting it."""
import json
from pathlib import Path
import pandas as pd
import torch
from .data import (HEALTH_LABELS, WINDOW_KEYS, WINDOW_TIMES, Windows, dump,
                   eligibility_summary, eligible_caches, prepare, target_for)
from .model import HybridCNN
from .evaluate import score,report

def predict(experiment,dataset,names,evaluation=False):
    exp = Path(experiment)
    art = exp / "artifacts"
    target = target_for(dataset)
    provenance = json.loads((art / "provenance.json").read_text())
    if provenance["dataset"] != dataset or provenance.get("target", "nozzle_health") != target:
        raise ValueError("Prediction dataset or target differs from training")
    cfg=json.loads((art/"config.json").read_text());norm=json.loads((art/"preprocessing.json").read_text())
    if evaluation:
        if provenance.get("smoke_window_limit"):raise ValueError("Smoke models cannot receive final-test evaluation")
        split=json.loads((art/"splits.json").read_text());names=split["test"]
        if split["validation"]:raise ValueError("Use a final-trained model for reserved test evaluation")
    caches = [prepare(dataset, n, cfg["preprocessing"]) for n in names]
    usable, skipped = eligible_caches(caches)
    dest = exp / ("test_evaluation" if evaluation else "predictions")
    dest.mkdir(exist_ok=True)
    if caches and all((path / "eligibility.csv").is_file() for path in caches):
        dump(dest / "eligibility.json", eligibility_summary(caches))
    if usable:
        torch.set_num_threads(cfg["threads"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = HybridCNN.from_config(cfg).to(device)
        model.load_state_dict(torch.load(art/"model.pt",map_location=device,weights_only=True))
        ds = Windows(usable, norm)
        try:
            frame, _ = score(model, ds, device, cfg["batch_size"], cfg["threshold"])
        finally:
            ds.close()
    else:
        frame = pd.DataFrame(columns=[*WINDOW_KEYS, *WINDOW_TIMES, "true", "predicted", "failing_score", "loss"])
    if evaluation:
        report(frame, dest, "test", cfg["threshold"], dataset, skipped_runs=skipped)
    else:
        dump(dest / "skipped_runs.json", skipped)
        for name,f in frame.groupby("run_id"):
            f = f.drop(columns=["loss"])
            f[f"{target}_failing_score"] = f.pop("failing_score")
            f[f"{target}_predicted"] = f.pop("predicted").map({value: label for label, value in HEALTH_LABELS.items()})
            f.to_csv(dest / (name + "_predictions.csv"), index=False)
    return frame
