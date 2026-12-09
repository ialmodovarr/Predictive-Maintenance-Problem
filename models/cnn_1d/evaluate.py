"""RF/XGBoost-compatible window metrics and per-run summaries."""
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score,recall_score,f1_score,balanced_accuracy_score,confusion_matrix
from .data import dump, target_for

def metrics(frame):
    t=frame.true.to_numpy();p=frame.predicted.to_numpy();both=len(np.unique(t))==2
    per_run = []
    for run_id, windows in frame.groupby("run_id"):
        per_run.append(dict(
            run_id=run_id,
            true=int(windows.get("run_true", windows.true).max()),
            healthy_windows=int(windows.true.eq(0).sum()),
            failing_windows=int(windows.true.eq(1).sum()),
            confusion_matrix=confusion_matrix(windows.true, windows.predicted, labels=[0, 1]).tolist(),
            fraction_predicted_failing=float(windows.predicted.mean()),
            mean_failing_score=float(windows.failing_score.mean()),
        ))
    return dict(evaluated_runs=sorted(frame.run_id.unique()),skipped_runs=[],windows=len(frame),classes_in_evaluation=sorted(int(x) for x in np.unique(t)),
        precision=float(precision_score(t,p,zero_division=0)) if both else None,
        recall=float(recall_score(t,p,zero_division=0)) if 1 in t else None,
        f1=float(f1_score(t,p,zero_division=0)) if both else None,
        balanced_accuracy=float(balanced_accuracy_score(t,p)) if both else None,
        confusion_matrix=confusion_matrix(t,p,labels=[0,1]).tolist() if len(t) else [[0,0],[0,0]],
        per_run=per_run)

def score(model,dataset,device,batch_size,threshold):
    model.eval();scores=[];losses=[]
    with torch.no_grad():
        for x,t,y,w in DataLoader(dataset,batch_size=batch_size,shuffle=False):
            logits=model(x.to(device),t.to(device));loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y.to(device),reduction="none")
            losses.extend(loss.cpu().tolist());scores.extend(torch.sigmoid(logits).cpu().tolist())
    f=dataset.frame.drop(columns=["local_index","array_index"]).copy();f["failing_score"]=scores;f["predicted"]=(np.array(scores)>=threshold).astype(int)
    f["loss"]=losses
    return f,float(f.groupby("run_id").loss.mean().mean())

def report(frame,path,protocol,threshold,dataset,skipped_runs=()):
    path.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path/(protocol+"_predictions.csv"),index=False)
    result=dict(protocol=protocol,dataset=dataset,threshold=threshold,targets={target_for(dataset):{"trained":True,"evaluation":metrics(frame)}})
    result["targets"][target_for(dataset)]["evaluation"]["skipped_runs"] = sorted(skipped_runs)
    if "loss" in frame:
        result["run_balanced_loss"] = float(frame.groupby("run_id").loss.mean().mean()) if len(frame) else None
    dump(path/"metrics.json",result);return result
