"""Run-isolated training, cross-validation, and development-only final fitting."""
import json,random,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from .data import (ROOT, DEFAULT_DATASET, FEATURES, HEALTH_LABELS, Windows, dump,
                   eligibility_summary, eligible_caches, labels, normalization, prepare, source_root, target_for)
from .model import HybridCNN
from .evaluate import score,report

def partitions(dataset,split_file=None):
    root = source_root(dataset)
    if split_file is not None:
        path = Path(split_file)
    elif dataset == DEFAULT_DATASET:
        path = root / "cnn_split.json"
    elif dataset == "mock":
        path = ROOT / "data/mock_metadata/split.json"
    else:
        raise ValueError("Legacy real data requires an explicit split JSON")
    split = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(split, dict):
        raise ValueError(f"{path}: expected a JSON object")
    dev, test = split.get("train_validation"), split.get("test")
    for name, runs in (("train_validation", dev), ("test", test)):
        if not isinstance(runs, list) or not runs or not all(isinstance(run, str) for run in runs):
            raise ValueError(f"{path}: {name} must be a nonempty list of run names")
    assigned = dev + test
    if len(set(assigned)) != len(assigned):
        raise ValueError(f"{path}: duplicate or overlapping split runs")
    labels(dataset, assigned)
    if dataset == DEFAULT_DATASET:
        available = {folder.name for folder in root.glob("run_*") if folder.is_dir()}
        if missing := available - set(assigned):
            raise ValueError(f"{path}: missing assignments for {sorted(missing)}")
    return sorted(dev), sorted(test)

def folds(dataset, dev, seed):
    dev = sorted(dev)
    y = labels(dataset, dev)
    if min(y.count(0), y.count(1)) < 4:
        raise ValueError("Four-fold CV requires at least four runs of each class")
    split_seed = 42 if dataset == DEFAULT_DATASET else seed
    splitter = StratifiedKFold(4, shuffle=True, random_state=split_seed)
    return [([dev[i] for i in train], [dev[i] for i in val]) for train, val in splitter.split(dev, y)]

def training_weights(windows: Windows, mode: str) -> np.ndarray:
    """Start from equal-run weights and optionally give each window class equal total weight."""
    if mode == "equal_run":
        return windows.weights
    if mode != "class_balanced":
        raise ValueError(f"Unknown training weight mode: {mode}")
    targets = windows.frame.true.to_numpy()
    if set(np.unique(targets)) != {0, 1}:
        raise ValueError("Class-balanced training requires eligible windows of both binary classes")
    targets = targets.astype(np.intp, copy=False)
    class_mass = np.bincount(targets, weights=windows.weights)
    weights = windows.weights / class_mass[targets]
    return (weights / weights.mean()).astype(np.float32)


def fit(dataset,train_names,val_names,test_names,cfg,out,limit=None,final_schedule=None,resume=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=resume);art=out/"artifacts";art.mkdir(exist_ok=resume)
    seed=cfg["seed"];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(cfg["threads"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if set(train_names)&set(val_names+test_names) or set(val_names)&set(test_names):raise ValueError("Partition overlap")
    if set(labels(dataset,train_names))!={0,1}:raise ValueError("Training requires both classes")
    train_caches = [prepare(dataset, n, cfg["preprocessing"]) for n in train_names]
    val_caches = [prepare(dataset, n, cfg["preprocessing"]) for n in val_names]
    caches, skipped_train = eligible_caches(train_caches)
    usable_val, skipped_val = eligible_caches(val_caches)
    if not resume:
        dump(art / "skipped_runs.json", dict(training=skipped_train, validation=skipped_val))
        for part, paths in (("training", train_caches), ("validation", val_caches)):
            if paths and all((p / "eligibility.csv").exists() for p in paths):
                dump(art / f"{part}_eligibility.json", eligibility_summary(paths))
    if not caches or (val_names and not usable_val):
        raise ValueError("Training or validation partition has no eligible windows")
    norm=normalization(caches,limit);tr=Windows(caches,norm,limit)
    va = Windows(usable_val, norm, limit) if val_names else None
    if dataset == DEFAULT_DATASET and set(tr.frame.true) != {0, 1}:
        raise ValueError("Eligible training windows must include both printer_health classes")
    if dataset == DEFAULT_DATASET and va is not None and set(va.frame.true) != {0, 1}:
        raise ValueError("Eligible validation windows must include both printer_health classes")
    tr.weights = training_weights(tr, cfg.get("weight_mode", "equal_run"))
    target = target_for(dataset)
    cache_manifests = [json.loads((p/"manifest.json").read_text()) for p in train_caches]
    if resume:
        old_provenance=json.loads((art/"provenance.json").read_text())
        if (old_provenance["dataset"] != dataset or old_provenance.get("target", "nozzle_health") != target
                or old_provenance.get("smoke_window_limit") != limit
                or old_provenance["cache_manifests"] != cache_manifests):
            raise ValueError("Resume source provenance differs")
        previous=json.loads((art/"config.json").read_text());saved=json.loads((art/"splits.json").read_text())
        if previous!=cfg or saved!=dict(train=train_names,validation=val_names,test=test_names) or json.loads((art/"preprocessing.json").read_text())!=norm:
            raise ValueError("Resume inputs/config differ from the saved experiment")
        skip_path = art / "skipped_runs.json"
        saved_skips = json.loads(skip_path.read_text()) if skip_path.exists() else dict(training=[], validation=[])
        if saved_skips != dict(training=skipped_train, validation=skipped_val):
            raise ValueError("Resume skipped runs differ from the saved experiment")
    dump(art/"preprocessing.json",norm);dump(art/"config.json",cfg);dump(art/"splits.json",dict(train=train_names,validation=val_names,test=test_names))
    dump(art/"provenance.json",dict(dataset=dataset,target=target,label_mapping=HEALTH_LABELS,features=FEATURES,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device=str(device),smoke_window_limit=limit,cache_manifests=cache_manifests))
    model = HybridCNN.from_config(cfg).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"],betas=(.9,.999),eps=1e-8)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,patience=3,threshold=cfg["min_delta"],threshold_mode="abs",min_lr=1e-6)
    history=[];best=float("inf");significant=float("inf");bad=0;best_epoch=0
    start_epoch=1
    if resume:
        state=torch.load(art/"resume_checkpoint.pt",map_location=device,weights_only=False)
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);scheduler.load_state_dict(state["scheduler"])
        start_epoch=state["epoch"]+1;best_epoch=state["best_epoch"];best=state["best_loss"];significant=state["significant"];bad=state["bad_epochs"]
        torch.set_rng_state(state["torch_rng"].cpu());random.setstate(state["python_rng"]);np.random.set_state(state["numpy_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:torch.cuda.set_rng_state_all(state["cuda_rng"])
        history=pd.read_csv(art/"history.csv").replace({np.nan:None}).to_dict("records")
        if bad>=cfg["patience"]:start_epoch=cfg["epochs"]+1
    for epoch in range(start_epoch,cfg["epochs"]+1):
        if final_schedule is not None:
            for g in opt.param_groups:g["lr"]=final_schedule[epoch-1]
        lr=opt.param_groups[0]["lr"];model.train();total=0.
        for x,t,y,w in DataLoader(tr,batch_size=cfg["batch_size"],shuffle=True):
            opt.zero_grad();z=model(x.to(device),t.to(device));loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y.to(device),reduction="none")
            weighted=loss*w.to(device);weighted.mean().backward();opt.step();total+=weighted.detach().sum().item()
        val=None
        if va is not None:
            _,val=score(model,va,device,cfg["batch_size"],cfg["threshold"])
            if val<best:best=val;best_epoch=epoch;torch.save(model.state_dict(),art/"model.pt")
            if val<significant-cfg["min_delta"]:significant=val;bad=0
            else:bad+=1
            scheduler.step(val)
        else:best_epoch=epoch;torch.save(model.state_dict(),art/"model.pt")
        history.append(dict(epoch=epoch,train_loss=total/len(tr),validation_loss=val,learning_rate=lr));pd.DataFrame(history).to_csv(art/"history.csv",index=False)
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,best_epoch=best_epoch,best_loss=best,significant=significant,bad_epochs=bad,torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),art/"resume_checkpoint.pt")
        print(f"epoch {epoch}: train={total/len(tr):.6f}, validation={val}",flush=True)
        if va is not None and bad>=cfg["patience"]:break
    dump(art/"selection.json",dict(best_epoch=best_epoch,final_schedule=final_schedule))
    if va is not None:
        model.load_state_dict(torch.load(art/"model.pt",map_location=device,weights_only=True));f,_=score(model,va,device,cfg["batch_size"],cfg["threshold"]);report(f,art,"validation",cfg["threshold"],dataset,skipped_runs=skipped_val)
    tr.close()
    if va is not None:va.close()
    return out

def cross_validate(dataset,dev,test,cfg,out,limit=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);frames=[];epochs=[];histories=[];skipped=[]
    for i,(tr,va) in enumerate(folds(dataset,dev,cfg["seed"])):
        fold=fit(dataset,tr,va,test,cfg,out/f"fold_{i}",limit)
        a=fold/"artifacts";frames.append(pd.read_csv(a/"validation_predictions.csv"));epochs.append(json.loads((a/"selection.json").read_text())["best_epoch"]);histories.append(pd.read_csv(a/"history.csv").learning_rate.tolist())
        skipped.extend(json.loads((a / "skipped_runs.json").read_text())["validation"])
    n=max(1,int(np.median(epochs)));schedule=[float(np.median([h[min(i,len(h)-1)] for h in histories])) for i in range(n)]
    target = target_for(dataset)
    report(pd.concat(frames,ignore_index=True),out/"artifacts",f"{target}_oof",cfg["threshold"],dataset,skipped_runs=skipped)
    dump(out/"artifacts/final_plan.json",dict(epochs=n,learning_rates=schedule,development=dev,test=test,dataset=dataset,target=target,config=cfg,smoke=limit is not None))
