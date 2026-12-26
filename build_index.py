"""Build the offline evidence index from pinned local O*NET CSV files."""
import json
from pathlib import Path
import numpy as np
from career_evidence import INDEX, LocalEmbedder, build_documents

if __name__=='__main__':
    docs=build_documents()
    texts=[f"Occupation: {d['title']}. {d['text']}" for d in docs]
    print(f'Embedding {len(texts)} O*NET evidence passages on CPU...',flush=True)
    vectors=LocalEmbedder().encode(texts)
    INDEX.mkdir(parents=True,exist_ok=True)
    (INDEX/'documents.json').write_text(json.dumps(docs,ensure_ascii=False,indent=2),encoding='utf-8')
    np.savez_compressed(INDEX/'embeddings.npz',vectors=vectors)
    print('Saved',len(docs),'passages',vectors.shape,flush=True)
