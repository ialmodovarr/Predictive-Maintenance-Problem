"""Hybrid CNN CLI; all generated outputs are separate from original recordings."""
import argparse,json,sys
import math
import re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from models.cnn_1d.data import DATASET_ROOTS, DEFAULT_DATASET, prepare, target_for
from models.cnn_1d.train import partitions,folds,fit,cross_validate
from models.cnn_1d.predict import predict


def saved_final_plan(artifacts):
    """Read the configuration and fixed schedule of a completed final fit."""
    cfg = json.loads((artifacts / "config.json").read_text())
    split = json.loads((artifacts / "splits.json").read_text())
    provenance = json.loads((artifacts / "provenance.json").read_text())
    selection = json.loads((artifacts / "selection.json").read_text())
    epochs = cfg["epochs"]
    rates = selection["final_schedule"]
    if (split["validation"] or provenance.get("smoke_window_limit") is not None
            or type(epochs) is not int or epochs < 1 or selection["best_epoch"] != epochs
            or not isinstance(rates, list) or len(rates) != epochs
            or any(type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
                   for rate in rates)
            or not (artifacts / "model.pt").is_file()):
        raise ValueError("Retraining requires a completed final experiment with a fixed schedule")
    return dict(config=cfg, development=split["train"], test=split["test"],
                dataset=provenance["dataset"], target=provenance.get("target", "nozzle_health"),
                smoke=False, epochs=epochs, learning_rates=rates)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("command",choices=["prepare","train","cross-validate","final-train","evaluate","predict"])
    p.add_argument("--dataset", choices=DATASET_ROOTS, default=DEFAULT_DATASET,
                   help="recording dataset (default: %(default)s)")
    p.add_argument("--config",type=Path);p.add_argument("--split-file")
    p.add_argument("--experiment-group",
                   help="parent folder shared by related training and evaluation experiments")
    p.add_argument("--runs",nargs="+");p.add_argument("--experiment");p.add_argument("--smoke",action="store_true");p.add_argument("--resume",action="store_true")
    plan_source = p.add_mutually_exclusive_group()
    plan_source.add_argument("--cv-experiment")
    plan_source.add_argument("--retrain-from", metavar="EXPERIMENT",
                             help="with final-train, reuse a completed final experiment's saved training recipe")
    a = p.parse_args()
    if a.retrain_from is not None and (a.command != "final-train" or a.config is not None
                                       or a.smoke or a.resume):
        p.error("--retrain-from requires final-train and supplies the complete training config")
    cfg = None
    if a.retrain_from is None:
        cfg = json.loads((a.config or Path(__file__).with_name("config.json")).read_text())
    dev,test=partitions(a.dataset,a.split_file)
    base=Path(__file__).parent/"experiments"
    if a.dataset == DEFAULT_DATASET:
        base /= DEFAULT_DATASET
    if a.experiment_group is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", a.experiment_group):
            p.error("--experiment-group must contain only letters, numbers, hyphens, or underscores")
        base /= a.experiment_group
    if a.command=="prepare":
        names = a.runs or dev
        if set(names) - set(dev):
            raise ValueError("Preparation command is development-only; test preparation occurs during final evaluation")
        for name in names:
            prepare(a.dataset,name,cfg["preprocessing"])
        return
    if not a.experiment or Path(a.experiment).name!=a.experiment:raise ValueError("Provide a simple unique experiment name")
    out=base/a.experiment
    if a.command in ("evaluate","predict"):
        if a.command=="predict" and not a.runs:raise ValueError("Prediction requires --runs")
        predict(out,a.dataset,a.runs,a.command=="evaluate");return
    limit=8 if a.smoke else None
    if a.smoke:cfg["epochs"]=2
    if a.command=="train":
        tr,va=folds(a.dataset,dev,cfg["seed"])[0]
        if a.smoke:
            from models.cnn_1d.data import labels
            tr=[next(n for n,y in zip(tr,labels(a.dataset,tr)) if y==c) for c in (0,1)]
            va=[next(n for n,y in zip(va,labels(a.dataset,va)) if y==c) for c in (0,1)]
        fit(a.dataset,tr,va,test,cfg,out,limit,resume=a.resume)
    elif a.command=="cross-validate":cross_validate(a.dataset,dev,test,cfg,out,limit)
    else:
        if a.retrain_from is not None:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", a.retrain_from):
                p.error("--retrain-from must be a simple experiment name")
            source = base / a.retrain_from
            if source.resolve() == out.resolve():
                p.error("Use a new output experiment name for retraining")
            plan = saved_final_plan(source / "artifacts")
            cfg = plan["config"].copy()
        else:
            if not a.cv_experiment or Path(a.cv_experiment).name!=a.cv_experiment:
                raise ValueError("Provide --cv-experiment or --retrain-from")
            plan=json.loads((base/a.cv_experiment/"artifacts/final_plan.json").read_text())
        if (plan["smoke"] or plan["development"] != dev or plan["test"] != test
                or plan["dataset"] != a.dataset or plan["config"] != cfg
                or plan.get("target", "nozzle_health") != target_for(a.dataset)):
            raise ValueError("Final plan does not match this dataset/target/config or comes from smoke CV")
        cfg["epochs"]=plan["epochs"];fit(a.dataset,dev,[],test,cfg,out,final_schedule=plan["learning_rates"])
if __name__=="__main__":main()
