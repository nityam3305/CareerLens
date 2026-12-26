import json
from pathlib import Path
from career_evidence import EvidenceIndex

if __name__=='__main__':
    cases=json.loads(Path('retrieval_eval.json').read_text(encoding='utf-8'))
    index=EvidenceIndex(); results=[]
    for case in cases:
        hits=index.search(case['query'],k=5,min_score=-1)
        rank=next((i for i,x in enumerate(hits,1) if x['code'] in case['expected']),None)
        results.append({**case,'rank':rank,'returned_codes':[x['code'] for x in hits]})
    hit=sum(x['rank'] is not None for x in results)/len(results)
    mrr=sum(1/x['rank'] if x['rank'] else 0 for x in results)/len(results)
    out={'queries':len(results),'occupation_hit_at_5':hit,'occupation_mrr_at_5':mrr,'method':'Manually authored in-project questions; relevance is occupation-code match, not passage-level relevance. No independent annotations.', 'results':results}
    Path('data/index/retrieval_metrics.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print('Queries:',len(results),'occupation Hit@5:',round(hit,3),'occupation MRR@5:',round(mrr,3))
    for r in results:
        if not r['rank']: print('MISS:',r['query'],'returned',r['returned_codes'])
