import json
from pathlib import Path
import joblib
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from analysis_tools import mask_role_names

if __name__=='__main__':
    cases=json.loads(Path('evaluation_cases.json').read_text(encoding='utf-8'))
    model=joblib.load('career_model_13.joblib')
    texts=[mask_role_names(c['text']) for c in cases]; y=[c['label'] for c in cases]
    scores=model.predict_proba(texts); order=scores.argsort(axis=1)[:,::-1]
    top1=[str(model.classes_[r[0]]) for r in order]
    top3=[[str(model.classes_[i]) for i in r[:3]] for r in order]
    out={'dataset':'Manually authored fictional smoke examples, two per class; not representative or independently annotated','count':len(y),'accuracy':accuracy_score(y,top1),'macro_f1':f1_score(y,top1,labels=list(model.classes_),average='macro',zero_division=0),'top3_hit_rate':sum(label in pred for label,pred in zip(y,top3))/len(y),'labels':[str(x) for x in model.classes_],'confusion_matrix':confusion_matrix(y,top1,labels=model.classes_).tolist(),'cases':[{'label':a,'top1':b,'top3':c} for a,b,c in zip(y,top1,top3)]}
    Path('data/index/example_classification_metrics.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print('Fictional sanity examples:',len(y),'top-1:',round(out['accuracy'],3),'macro F1:',round(out['macro_f1'],3),'top-3:',round(out['top3_hit_rate'],3))
    for a,b in zip(y,top1):
        if a!=b: print('Expected:',a,'Predicted:',b)
