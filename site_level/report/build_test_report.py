# CELL 63 | Phase 2 manuscript evaluation | paste this whole file in one Colab cell
from pathlib import Path
from hashlib import sha256
from itertools import combinations
from zipfile import ZipFile
import io
import json
import tempfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score, roc_curve, matthews_corrcoef)

def phase2_test_report(root):
    root = Path(root)
    exp = root / "experiments"
    v6 = exp / "protocol_v6_multiview_finetune_seed2026/test_comparison_threshold05_v1"
    paths = {
        "DINOv2-Base": exp / "protocol_v12_dinov2base_matched_v6_seed2026/DINOv2-Base/test_epoch09_threshold05_v1/test_predictions.csv",
        **{name: v6 / name / "test_predictions.csv"
           for name in ("DINOv2-Small", "ResNet50", "ConvNeXt-Tiny")},
        "HOG+Linear SVM": exp / "protocol_v2_seed2026/HOG_LinearSVM/test_original_v2_margin0_v1/test_predictions.csv",
    }
    hog = "HOG+Linear SVM"
    classes = ["NonSafavid", "Safavid"]
    expected_cm = [(336,118,148,317), (338,116,162,303), (312,142,158,307),
                   (260,194,175,290), (252,202,219,246)]
    def need(condition, message):
        if not condition:
            raise ValueError(message)

    with ZipFile(root / "Phase2_site_seed42_v1_decodeQC1.zip") as archive:
        manifest_bytes = archive.read("metadata/split_manifest.csv")
    manifest_hash = sha256(manifest_bytes).hexdigest()
    need(manifest_hash == "b343c88a612bde56aebd9360ae9fff659a5027662fb6f6667b29481a14aa091e",
         "Unexpected manifest SHA-256")
    manifest = pd.read_csv(io.BytesIO(manifest_bytes), dtype=str, keep_default_na=False)
    need(len(manifest) == 4592 and manifest.ImageID.is_unique
         and manifest.SplitGroup.ne("").all() and manifest.Class.isin(classes).all()
         and manifest.groupby("SplitGroup").Split.nunique().max() == 1,
         "Manifest failed identity/group checks")
    count = manifest.groupby(["Split", "Class"]).agg(
        images=("ImageID", "size"), groups_with_class=("SplitGroup", "nunique")).reset_index()
    splits = manifest.groupby("Split").agg(images=("ImageID", "size"),
                                          groups=("SplitGroup", "nunique")).reset_index()
    need(splits.set_index("Split").to_dict("index") == {
        "test":{"images":919,"groups":127}, "train":{"images":3214,"groups":448},
        "val":{"images":459,"groups":64}}, "Unexpected split counts")
    test = manifest.loc[manifest.Split.eq("test")].set_index("ImageID")
    y = test.Class.map(dict(zip(classes, [0, 1]))).to_numpy(dtype=int)
    need(np.bincount(y).tolist() == [454,465], "Unexpected test class counts")
    groups, group_index = np.unique(test.SplitGroup.to_numpy(), return_inverse=True)
    group_sizes = np.bincount(group_index)
    model_scores, predictions, hashes = {}, {}, {}
    for (name, path), cm in zip(paths.items(), expected_cm):
        raw = path.read_bytes()
        hashes[name] = {"path": str(path), "sha256": sha256(raw).hexdigest()}
        frame = pd.read_csv(io.BytesIO(raw), dtype={"ImageID":str,"SplitGroup":str})
        need({"ImageID","SplitGroup","TrueLabel","PredictedLabel"}.issubset(frame),
             f"{name}: missing prediction columns: {list(frame.columns)}")
        need(frame.ImageID.is_unique and set(frame.ImageID) == set(test.index),
             f"{name}: test IDs are different")
        frame = frame.set_index("ImageID").loc[test.index]
        need(np.array_equal(frame.SplitGroup.to_numpy(), test.SplitGroup.to_numpy())
             and np.array_equal(pd.to_numeric(frame.TrueLabel).to_numpy(), y),
             f"{name}: group or reference label mismatch")
        p = pd.to_numeric(frame.PredictedLabel).to_numpy()
        need(np.isin(p, [0,1]).all(), f"{name}: invalid predictions")
        score_keys = ("SafavidScore", "Safavid_score", "DecisionMargin",
                      "DecisionScore", "Margin", "decision_margin", "decision_score")
        key = next((key for key in score_keys if key in frame), None)
        need(key is not None, f"{name}: score column not recognized: {list(frame.columns)}")
        score = pd.to_numeric(frame[key]).to_numpy(dtype=float)
        need(np.isfinite(score).all(), f"{name}: non-finite scores")
        if name != hog:
            need(((0 <= score) & (score <= 1)).all(), f"{name}: score outside [0, 1]")
        need(np.array_equal(p, score > (0 if name == hog else .5)),
             f"{name}: scores disagree with fixed decision rule")
        need(tuple(confusion_matrix(y,p,labels=[0,1]).ravel()) == cm,
             f"{name}: confusion matrix differs from the completed test run")
        model_scores[name], predictions[name] = score, p.astype(int)

    metrics = ["Accuracy","BalancedAccuracy","MacroF1","MeanGroupAccuracy","MCC"]
    def compute_from_groups(group_cm, weights):
        tn, fp, fn, tp = (weights @ group_cm).T
        ratio = lambda a,b: np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
        return np.column_stack((
            ratio(tn+tp,tn+fp+fn+tp),
            (ratio(tn,tn+fp)+ratio(tp,tp+fn))/2,
            (ratio(2*tn,2*tn+fp+fn)+ratio(2*tp,2*tp+fp+fn))/2,
            weights @ ((group_cm[:,0]+group_cm[:,3])/group_sizes) / weights.sum(axis=1),
            ratio(tp*tn-fp*fn, np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
        ))

    rng = np.random.default_rng(20261120)
    draws = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=10000)
    positives = np.bincount(group_index,weights=y)
    valid = ((draws @ positives) > 0) & ((draws @ (group_sizes-positives)) > 0)
    draws = draws[valid]
    need(len(draws)>0, "No valid group bootstrap draws")
    unit = np.ones((1,len(groups)),dtype=int)
    totals, class_rows, group_rows, point, distributions, curve_rows = [], [], [], {}, {}, []
    colors = plt.get_cmap("tab10").colors
    roc_fig, (roc_ax, pr_ax) = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    roc_ax.plot([0,1],[0,1],ls="--",color=".45",lw=1)
    pr_ax.axhline(y.mean(),ls="--",color=".45",lw=1,label=f"Prevalence = {y.mean():.3f}")
    for (name,p), color in zip(predictions.items(),colors):
        score = model_scores[name]
        group_cm = np.bincount(4*group_index+2*y+p,minlength=4*len(groups)).reshape(-1,4)
        point[name] = compute_from_groups(group_cm,unit)[0]
        distributions[name] = compute_from_groups(group_cm,draws)
        need(np.isclose(point[name][-1], matthews_corrcoef(y,p)), f"{name}: MCC check failed")
        auroc, ap = roc_auc_score(y,score), average_precision_score(y,score)
        tn,fp,fn,tp = group_cm.sum(axis=0)
        row = dict(Model=name, Correct=int(tn+tp), Images=len(y), Groups=len(groups),
                   ROCAUC=auroc, AP=ap, TN=tn, FP=fp, FN=fn, TP=tp)
        bounds = np.quantile(distributions[name],[.025,.975],axis=0)
        for i,key in enumerate(metrics):
            row[key] = point[name][i]
            row[f"{key}_CI_low"],row[f"{key}_CI_high"] = bounds[:,i]
        totals.append(row)
        per_class = zip(*precision_recall_fscore_support(y,p,labels=[0,1],zero_division=0))
        for label,(precision,recall,f1,support) in zip(classes,per_class):
            class_rows.append(dict(Model=name, Class=label, Precision=precision,
                                   Recall=recall, F1=f1, Support=support))
        for g,n,(gtn,gfp,gfn,gtp) in zip(groups,group_sizes,group_cm):
            group_rows.append(dict(Model=name, SplitGroup=g, Images=n,
                                   Accuracy=(gtn+gtp)/n,TN=gtn,FP=gfp,FN=gfn,TP=gtp))
        fpr,tpr,t_roc = roc_curve(y,score,drop_intermediate=False)
        precision,recall,t_pr = precision_recall_curve(y,score)
        roc_ax.plot(fpr,tpr,color=color,label=f"{name} ({auroc:.3f})")
        pr_ax.step(recall,precision,where="post",color=color,label=f"{name} ({ap:.3f})")
        curve_rows.extend((name,"ROC",x,z,t) for x,z,t in zip(fpr,tpr,t_roc))
        curve_rows.extend((name,"PR",x,z,t) for x,z,t in
                          zip(recall,precision,np.r_[t_pr,np.nan]))
    roc_ax.set(xlabel="False positive rate",ylabel="True positive rate",title="a   ROC")
    pr_ax.set(xlabel="Recall",ylabel="Precision",title="b   Precision–recall")
    for ax, loc in [(roc_ax,"lower right"),(pr_ax,"lower left")]:
        ax.set(xlim=(0,1),ylim=(0,1.02))
        ax.legend(loc=loc,fontsize=7,frameon=False)

    paired = []
    for a,b in combinations(predictions,2):
        deltas = 100*(distributions[a]-distributions[b])
        for i,key in enumerate(metrics[:4]):
            lo,hi = np.quantile(deltas[:,i],[.025,.975])
            paired.append(dict(ModelA=a,ModelB=b,Metric=key,
                               Difference_pp=100*(point[a][i]-point[b][i]),
                               CI_low_pp=lo,CI_high_pp=hi,
                               Comparison="Classical baseline comparison" if hog in (a,b)
                               else "Shared deep model procedure"))

    result = pd.DataFrame(totals)
    ci_fig, axes = plt.subplots(1,2,figsize=(9.2,3.5),sharey=True,layout="constrained")
    for ax,key in zip(axes,["Accuracy","MacroF1"]):
        for i,row in result.iterrows():
            value,lo,hi = 100*row[[key,f"{key}_CI_low",f"{key}_CI_high"]].to_numpy(dtype=float)
            ax.hlines(i,lo,hi,color=colors[i],lw=2)
            ax.scatter(value,i,color=colors[i],s=24,zorder=3)
        ax.set(xlabel=f"{key.replace('MacroF1','Macro-F1')} (%)",xlim=(0,100))
        ax.set_yticks(range(len(result)),labels=result.Model)
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()

    output = exp / "manuscript_test_report_v12_v1"
    exp.mkdir(parents=True,exist_ok=True)
    need(not output.exists(), f"Report already exists at {output}. Keep it or use a new output version.")
    with tempfile.TemporaryDirectory(dir=exp,prefix=".manuscript_report_") as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        tables = {
            "dataset_counts":count,"split_totals":splits,"test_metrics":result,
            "per_class_metrics":pd.DataFrame(class_rows),"paired_group_CI":pd.DataFrame(paired),
            "group_accuracy":pd.DataFrame(group_rows),
            "roc_pr_points":pd.DataFrame(curve_rows,columns=["Model","Curve","X","Y","Threshold"]),
        }
        for name,table in tables.items():
            table.to_csv(stage/f"{name}.csv",index=False)
        for name,fig in [("ROC_PR",roc_fig),("accuracy_macroF1_group_CI",ci_fig)]:
            fig.savefig(stage/f"{name}.pdf",bbox_inches="tight")
            fig.savefig(stage/f"{name}.png",dpi=300,bbox_inches="tight")
            plt.close(fig)
        (stage/"analysis_metadata.json").write_text(json.dumps(dict(
            manifest_sha256=manifest_hash,predictions=hashes,bootstrap_seed=20261120,
            bootstrap_draws=10000,valid_draws=len(draws),resampling_unit="SplitGroup",
            majority_accuracy=float(y.mean()),reference_class="Safavid",
            numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
            notes="Paired percentile intervals conditional on fitted models. No refitting. "
                  "Pairwise intervals are descriptive and have no multiplicity adjustment. "
                  "ROC-AUC and AP shown as point estimates."),indent=2))
        stage.rename(output)
    print("CELL 63 COMPLETE |", output)
    print(f"Group bootstrap: {len(draws)}/10000 valid draws")
    print(result[["Model","Correct","Accuracy","Accuracy_CI_low","Accuracy_CI_high",
                  "MacroF1","MacroF1_CI_low","MacroF1_CI_high","MCC"]].to_string(index=False))
    print("Base minus Small | paired group bootstrap")
    print(pd.DataFrame(paired).query("ModelA == 'DINOv2-Base' and ModelB == 'DINOv2-Small'").to_string(index=False))

if __name__ == "__main__":
    from google.colab import drive
    drive.mount("/content/drive")
    phase2_test_report("/content/drive/MyDrive/Phase2_site_seed42_v1_decodeQC1")