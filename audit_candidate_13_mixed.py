"""Audit and evaluate an experimental 8-category classifier; never replaces the app model."""
import argparse, collections, hashlib, json, re
from pathlib import Path
import joblib
import numpy as np
import pyarrow.parquet as pq
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

ROLE_MAP = {
    "data scientist": "Data Scientist",
    "machine learning engineer": "Machine Learning Engineer",
    "security engineer": "Security Specialist",
    "frontend engineer": "Frontend Developer",
    "backend engineer": "Backend Developer",
    "full stack developer": "Full Stack Developer",
    "data analyst": "Data Analyst",
    "database administrator": "DB Administrator",
    "network engineer": "Networking Specialist",
    "systems administrator": "System Administrator",
    "cloud engineer": "Cloud Engineer",
    "data engineer": "Data Engineer",
    "devops engineer": "DevOps Engineer",
}
# Explicit title strings are removed even when they refer to previous jobs.
MASKS = sorted(set(ROLE_MAP) | {x.lower() for x in ROLE_MAP.values()} | {"front end developer", "back end developer", "full-stack developer", "machine-learning engineer"}, key=len, reverse=True)

def prepare_profile(profile):
    """Use skills and work/project descriptions only; no title, biography or demographics."""
    parts = []
    user = profile.get("user") or {}
    if isinstance(user, dict):
        parts.extend(x for x in (user.get("skills") or []) if isinstance(x, str))
    for key in ("experience", "projects"):
        for item in profile.get(key) or []:
            if isinstance(item, dict) and isinstance(item.get("description"), str):
                parts.append(item["description"])
    raw = " ".join(parts)
    matched = any(re.search(r"(?<!\w)" + re.escape(role) + r"(?!\w)", raw, flags=re.I) for role in MASKS)
    for role in MASKS:
        raw = re.sub(r"(?<!\w)" + re.escape(role) + r"(?!\w)", " ", raw, flags=re.I)
    return re.sub(r"\s+", " ", raw).strip(), matched

def get_metrics(y, pred, labels):
    return {"count": len(y), "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0), "by_role": classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--original-test", required=True)
    ap.add_argument("--original-train", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out", default="candidate_13_mixed_results")
    args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True, exist_ok=True)
    table=pq.read_table(args.data, columns=["profile_id", "seed_role", "profile_json"])
    records=[]; malformed=0; masked=0
    for row in table.to_pylist():
        role=(row["seed_role"] or "").strip().lower()
        if role not in ROLE_MAP: continue
        try: profile=json.loads(row["profile_json"]); text, had_title=prepare_profile(profile)
        except (TypeError, ValueError, AttributeError): malformed+=1; continue
        if not text: malformed+=1; continue
        masked+=had_title
        # Same normalized input stays within one split regardless of labels.
        fingerprint=hashlib.sha256(text.lower().encode('utf-8')).hexdigest()
        records.append((row['profile_id'], ROLE_MAP[role], text, fingerprint))
    labels=sorted(set(ROLE_MAP.values())); groups=np.array([r[3] for r in records]); y=np.array([r[1] for r in records]); X=np.array([r[2] for r in records], dtype=object)
    by_hash=collections.defaultdict(set)
    for _,label,_,fingerprint in records: by_hash[fingerprint].add(label)
    conflicts=sum(len(v)>1 for v in by_hash.values())
    if conflicts: raise ValueError(f"Conflicting labels for {conflicts} duplicate inputs; audit before training.")
    split=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
    train, other=next(split.split(X,y,groups))
    val_rel, test_rel=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=43).split(X[other],y[other],groups[other]))
    val, test=other[val_rel], other[test_rel]
    for name, idx in (("train",train),("validation",val),("test",test)):
        counts=collections.Counter(y[idx]); print(name, len(idx), dict(counts),flush=True)
        if any(counts[label] < 10 for label in labels): raise ValueError('Insufficient examples in '+name)
    model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2),LogisticRegression(max_iter=2000,random_state=42))
    # Add original training records only. Weight them to balance the two generators.
    from prepare_data import make_input
    old = Dataset.from_file(args.original_train).select_columns(["desired_position", "ground_truth"])
    old_X, old_y = [], []
    for item in old:
        if item["desired_position"] in labels:
            text=make_input(json.loads(item["ground_truth"]))
            for role in MASKS:
                text=re.sub(r"(?<!\w)" + re.escape(role) + r"(?!\w)", " ", text, flags=re.I)
            text=re.sub(r"\s+", " ", text).strip()
            if text: old_X.append(text); old_y.append(item["desired_position"])
    combined_X=list(X[train])+old_X
    combined_y=list(y[train])+old_y
    sample_weight=np.concatenate([np.ones(len(train)), np.full(len(old_X),6.0)])
    model.fit(combined_X, combined_y, logisticregression__sample_weight=sample_weight)
    print("Added original training records:",len(old_X),"weight: 6",flush=True)
    report={"dataset":"akzaidan/People", "revision":"82242bb397d893284643c29f85d5dae082e02ad2", "dataset_sha256":hashlib.file_digest(open(args.data,'rb'),'sha256').hexdigest(), "mapping":ROLE_MAP, "mixed_training": {"original_training_rows": len(old_X), "original_sample_weight": 6, "new_training_rows": len(train)}, "rows":len(records), "unusable":malformed, "inputs_with_exact_role_title_masked":int(masked), "duplicate_input_records":len(records)-len(by_hash), "conflicting_input_groups":conflicts, "split":"GroupShuffleSplit 80/10/10, normalized text SHA-256, seeds 42/43", "limitations":["Synthetic data, occupation-seeded generation, not independently labeled real resumes.","Removed known exact role titles; indirect and variant leakage may persist.","Generated profile fields differ from extracted PDF text.","Validation and test are generated by the same source and are not real-world validation."]}
    for name,idx in (("validation",val),("test",test)):
        pred=model.predict(X[idx]); report[name]=get_metrics(y[idx],pred,labels)
        print(name,'accuracy',round(report[name]['accuracy'],3),'macro F1',round(report[name]['macro_f1'],3),flush=True)
    # Previously evaluated original synthetic test, only labels both models can predict.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prepare_data import make_input
    original=Dataset.from_file(args.original_test).select_columns(['desired_position','ground_truth'])
    common=['Data Scientist','Machine Learning Engineer','Security Specialist','DB Administrator','Networking Specialist','System Administrator']
    ex=[]; ey=[]
    for row in original:
        if row['desired_position'] in common:
            text=make_input(json.loads(row['ground_truth']))
            if text: ex.append(text); ey.append(row['desired_position'])
    baseline=joblib.load(args.baseline)
    report['external_original_test']={"warning":"Previously evaluated original synthetic test. Original generator contributed training examples; this is an exploratory reused test, not an independent real-resume evaluation.","support":dict(collections.Counter(ey)),"baseline":get_metrics(ey,baseline.predict(ex),common),"candidate":get_metrics(ey,model.predict(ex),common)}
    for name in ('baseline','candidate'):
        x=report['external_original_test'][name]; print('original synthetic test',name, 'n',x['count'],'accuracy',round(x['accuracy'],3),'macro F1',round(x['macro_f1'],3),flush=True)
    joblib.dump(model,out/'candidate_model.joblib')
    (out/'candidate_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Saved experimental model and metrics to',out,flush=True)

if __name__=='__main__': main()
