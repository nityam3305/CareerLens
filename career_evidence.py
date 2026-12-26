"""O*NET evidence, local semantic retrieval and conservative skill matching."""
import csv
import json
import re
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
LOCAL_DEPS=ROOT.parent / "local_deps"
if LOCAL_DEPS.is_dir(): sys.path.append(str(LOCAL_DEPS))
ONET=ROOT / "data" / "onet"
EMBED=ROOT / "data" / "embedding"
INDEX=ROOT / "data" / "index"

# Approximate mapping: the O*NET SOC taxonomy does not have a one-to-one
# occupation for every modern job title. Shown in the UI, not treated as fact.
ROLE_CODES={
 "Data Scientist":"15-2051.00", "Machine Learning Engineer":"15-1252.00",
 "Security Specialist":"15-1212.00", "Frontend Developer":"15-1254.00",
 "Backend Developer":"15-1252.00", "Full Stack Developer":"15-1252.00",
 "Data Analyst":"15-2051.00", "DevOps Engineer":"15-1252.00",
 "DB Administrator":"15-1242.00", "Networking Specialist":"15-1241.00",
 "System Administrator":"15-1244.00", "Cloud Engineer":"15-1241.00",
 "Data Engineer":"15-1243.00",
}

SKILL_ALIASES={
 "Python":("python",), "SQL":("sql", "structured query language"),
 "Java":("java",), "JavaScript":("javascript",), "TypeScript":("typescript",),
 "C++":("c++",), "C#":("c#",), "C":("c",), "Go":("golang", "go"),
 "HTML":("html", "hypertext markup language"), "CSS":("css", "cascading style sheets"),
 "React":("react", "react.js"), "Node.js":("node.js", "nodejs"),
 "AWS":("aws", "amazon web services"), "Azure":("azure",),
 "Docker":("docker",), "Kubernetes":("kubernetes",), "Linux":("linux",),
 "Git":("git",), "GitHub":("github",), "GitLab":("gitlab",),
 "PostgreSQL":("postgresql", "postgres"), "MySQL":("mysql",), "MongoDB":("mongodb",),
 "NoSQL":("nosql",), "Pandas":("pandas",), "NumPy":("numpy",),
 "Scikit-learn":("scikit-learn", "sklearn"), "PyTorch":("pytorch",),
 "TensorFlow":("tensorflow",), "Power BI":("power bi",), "Tableau":("tableau",),
 "Excel":("excel",), "Apache Kafka":("apache kafka", "kafka"),
 "Terraform":("terraform",), "Ansible":("ansible",), "Jenkins":("jenkins",),
 "Bash":("bash",), "PowerShell":("powershell",), "Snowflake":("snowflake",),
 "Spark":("pyspark", "apache spark"), "REST API":("rest api", "restful api", "rest apis"),
 "Machine learning":("machine learning",), "Deep learning":("deep learning",),
}
# Avoid treating common English "go" / "c" as precise skill mentions.
EXTRACTION_ALIASES={**SKILL_ALIASES, "Go":("golang",), "C":("c programming", "c language")}

def match_term(text,aliases):
    return any(re.search(r"(?<![\w+#])" + re.escape(a) + r"(?![\w+#])",text,flags=re.I) for a in aliases)

def find_skills(text):
    found={name for name, aliases in EXTRACTION_ALIASES.items() if match_term(text, aliases)}
    # C/C++ is an unambiguous common way of listing both languages. A lone
    # lowercase "c" remains excluded because it occurs in ordinary text.
    if re.search(r'(?<![\w+#])C\s*/\s*C\+\+(?![\w+#])', text):
        found.add('C')
    return sorted(found,key=str.lower)

def read_csv(name):
    with (ONET/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def occupation_data():
    return {r['O*NET-SOC Code']:r for r in read_csv('occupation_data.csv')}

def occupation_tech(code, resume_text):
    """Compare only vetted, recognized aliases against O*NET software examples."""
    if code not in set(ROLE_CODES.values()): raise ValueError('Unknown occupation')
    mentioned=set(find_skills(resume_text)); found={}
    for row in read_csv('software_skills.csv'):
        if row['O*NET-SOC Code']!=code: continue
        example=row['Workplace Example']
        for name,aliases in SKILL_ALIASES.items():
            # Generic "go" and "c" accepted here only as the complete source example.
            if name in ('Go','C'):
                match=example.strip().lower() in {x.lower() for x in aliases}
            else: match=match_term(example,aliases)
            if not match: continue
            item=found.setdefault(name,{'name':name,'examples':[], 'in_demand':False,'mentioned':name in mentioned})
            if example not in item['examples']: item['examples'].append(example)
            item['in_demand'] |= row['In Demand'].upper()=='Y'
    return sorted(found.values(),key=lambda x:(not x['in_demand'],x['name'].lower()))

def build_documents():
    codes=set(ROLE_CODES.values()); occupations=occupation_data(); docs=[]
    for code in sorted(codes):
        if code not in occupations: raise ValueError(f'Missing O*NET occupation {code}')
        occ=occupations[code]
        docs.append({'id':f'{code}:description','code':code,'title':occ['Title'],'kind':'description','text':occ['Description'],'source':'Occupation Data','url':f'https://www.onetonline.org/link/summary/{code}'})
    for row in read_csv('task_statements.csv'):
        code=row['O*NET-SOC Code']
        if code in codes and row.get('Task'):
            docs.append({'id':f"{code}:task:{row['Task ID']}",'code':code,'title':row['Title'],'kind':'task','text':row['Task'],'source':f"Task Statements, task {row['Task ID']}",'url':f'https://www.onetonline.org/link/summary/{code}'})
    # Software-skill evidence is chunked by occupation and records original examples.
    for code in sorted(codes):
        examples=[r['Workplace Example'] for r in read_csv('software_skills.csv') if r['O*NET-SOC Code']==code and r['In Demand']=='Y']
        for i in range(0,len(examples),10):
            chunk=examples[i:i+10]
            if chunk: docs.append({'id':f'{code}:software:{i//10}','code':code,'title':occupations[code]['Title'],'kind':'software','text':'In-demand software examples: '+', '.join(chunk)+'.','source':'Software Skills (In Demand)','url':f'https://www.onetonline.org/link/summary/{code}'})
    return docs

class LocalEmbedder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        model=EMBED/'model_quint8_avx2.onnx'; tokenizer=EMBED/'tokenizer.json'
        if not model.is_file() or not tokenizer.is_file(): raise FileNotFoundError('Local embedding model files are missing.')
        options=ort.SessionOptions(); options.intra_op_num_threads=2
        self.session=ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
        self.tokenizer=Tokenizer.from_file(str(tokenizer)); self.tokenizer.enable_truncation(max_length=256); self.tokenizer.enable_padding()
        self.input_names={x.name for x in self.session.get_inputs()}
    def encode(self,texts,batch_size=16):
        result=[]
        for start in range(0,len(texts),batch_size):
            batch=self.tokenizer.encode_batch(texts[start:start+batch_size]); ids=np.array([e.ids for e in batch],dtype=np.int64); mask=np.array([e.attention_mask for e in batch],dtype=np.int64)
            inputs={'input_ids':ids,'attention_mask':mask}
            if 'token_type_ids' in self.input_names: inputs['token_type_ids']=np.array([e.type_ids for e in batch],dtype=np.int64)
            output=self.session.run(None,inputs)[0]
            pooled=(output * mask[:,:,None]).sum(axis=1)/np.maximum(mask.sum(axis=1,keepdims=True),1)
            pooled=pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-12)
            result.extend(pooled.astype(np.float32))
        return np.asarray(result,dtype=np.float32)

class EvidenceIndex:
    def __init__(self):
        self.docs=json.loads((INDEX/'documents.json').read_text(encoding='utf-8'))
        with np.load(INDEX/'embeddings.npz',allow_pickle=False) as z: self.vectors=z['vectors']
        if len(self.docs)!=len(self.vectors): raise ValueError('Evidence index does not match its documents.')
        self.encoder=LocalEmbedder()
    def search(self,query,code=None,k=3,min_score=0.25):
        if not query.strip(): return []
        if code and code not in set(ROLE_CODES.values()): raise ValueError('Unknown occupation')
        query_vec=self.encoder.encode([query])[0]; scores=self.vectors @ query_vec
        order=np.argsort(-scores); output=[]
        for i in order:
            doc=self.docs[int(i)]
            if code and doc['code']!=code: continue
            score=float(scores[int(i)])
            if score < min_score: continue
            output.append({**doc,'similarity':score})
            if len(output)>=k: break
        return output
