import os
for k in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]: os.environ[k]="2"
import json,random,time,gc,hashlib,warnings
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import lightgbm as lgb
import mlp as B,semantic as v7
v2=B.v3.v2
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"
DATA=None
NAMES=["mlp","lr","knn","cooc","exact","tower"]
FEATURES=[f"{n}_{k}" for n in NAMES for k in ["score","rank"]]+["votes","symptom_count","symptom_freq_mean","symptom_freq_min","exact_matches","single","unseen","herb_freq","herb_weighted_freq","cooc_max","cooc_mean","exact_raw","semantic_pool_cos","semantic_max","semantic_mean"]

def data():
    global DATA
    if DATA is None:
        X,Y,ids,tids,items,_=B.v1.load()
        s=np.load(ROOT/'assets/symptoms_embeddings.npz',allow_pickle=False)
        h=np.load(ROOT/'assets/items_embeddings.npz',allow_pickle=False)
        official=pd.read_csv(B.v1.DATA/'symptoms.csv')
        assert np.array_equal(s['ids'],np.sort(official.symptom_id))
        assert np.array_equal(h['ids'],items)
        sv=s['vectors'];herbs=h['vectors']
        for z in [sv,herbs]:assert z.dtype==np.float32 and np.isfinite(z).all() and (np.linalg.norm(z,axis=1)>0).all()
        pooled=(np.asarray(X@sv)/np.maximum(X.getnnz(axis=1),1)[:,None]).astype(np.float32)
        DATA=(X,Y,ids,tids,items,pooled,herbs,sv)
    return DATA
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def bundle(a,b,folder,outer_val,labels=True):
    folder.mkdir(parents=True,exist_ok=True);X,Y,ids,tids,items,s,h,sv=data();allids=np.r_[ids,tids];a=np.asarray(a);b=np.asarray(b)
    assert not set(a)&set(b) and not set(a)&set(outer_val)
    fingerprint=hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest()
    if (folder/'complete.json').exists():
        assert json.loads((folder/'complete.json').read_text())['fingerprint']==fingerprint;return folder
    np.savez(folder/'patient_provenance.npz',fit_ids=allids[a],query_ids=allids[b],outer_validation_ids=allids[outer_val])
    x,y,q=X[a],Y[a],X[b];B.OUT=folder;v7.OUT=folder
    ck,score,_=B.train(x,y,q,B.BASE,42,17,'base_mlp');torch.save(ck,folder/'mlp.pt');np.save(folder/'score_mlp.npy',score);del ck,score;gc.collect()
    score=v2.logistic(x,y,q,1.);np.save(folder/'score_lr.npy',score);del score
    score=v2.knn(x,y,q,300,True,2);np.save(folder/'score_knn.npy',score);del score
    score=v2.cooc(x,y,q,10,True);np.save(folder/'score_cooc.npy',score);del score
    freq=np.asarray(x.sum(0)).ravel();pop=np.asarray(y.sum(0)).ravel();wy=y.multiply((5/(5+np.asarray(y.sum(1)).ravel()))[:,None]).tocsr();weighted=np.asarray(wy.sum(0)).ravel()
    condition=(x.T@y).toarray()/np.maximum(freq[:,None],1)
    keys=B.signatures(x);qkeys=B.signatures(q);stats={}
    for j,key in enumerate(keys):
        if key not in stats:stats[key]=[0,np.zeros(len(items),np.float32),np.zeros(len(items),np.float32)]
        r=stats[key];r[0]+=1;r[1][y[j].indices]+=1;r[2][y[j].indices]+=1/(5+y[j].getnnz())
    exact=np.zeros((len(b),len(items)),np.float32)
    for j,key in enumerate(qkeys):
        if key in stats:exact[j]=stats[key][2]/stats[key][0]
    np.save(folder/'score_exact.npy',exact);del exact
    out=v7.fit(x,y,s[a],q,s[b],h,'semantic_tower',25,'base_tower');np.save(folder/'score_tower.npy',out[25]);del out;gc.collect()
    scores=[np.load(folder/('score_'+name+'.npy'),mmap_mode='r') for name in NAMES]
    ranks=[np.argsort(np.argsort(-z,axis=1,kind='stable'),axis=1,kind='stable').astype(np.int16)+1 for z in scores]
    feats=[];labs=[];weights=[];candidates=[];groups=[];recall=[]
    for j,key in enumerate(qkeys):
        top=[np.argsort(-z[j],kind='stable')[:20] for z in scores]
        top=[v[scores[k][j,v]>0] for k,v in enumerate(top)]
        cand=np.unique(np.concatenate(top));assert set(np.argsort(-scores[0][j],kind='stable')[:5])<=set(cand)
        n=len(cand);groups.append(n);candidates.append(cand.astype(np.int16));columns=[]
        for z,r in zip(scores,ranks):columns.extend([z[j,cand],r[j,cand]])
        votes=sum(np.isin(cand,t).astype(np.float32) for t in top);match=stats.get(key);nn=match[0] if match is not None else 0
        columns += [votes,np.full(n,len(key)),np.full(n,float(freq[list(key)].mean()) if key else 0),np.full(n,float(freq[list(key)].min()) if key else 0),np.full(n,nn),np.full(n,len(key)==1),np.full(n,nn==0),pop[cand]/len(a),weighted[cand]/len(a)]
        co=condition[list(key)][:,cand] if key else np.zeros((1,n));raw=match[1][cand]/nn if nn else np.zeros(n)
        sem=sv[list(key)]@h[cand].T if key else np.zeros((1,n));pooled=s[b[j]];pooled=pooled/max(float(np.linalg.norm(pooled)),1e-8)
        columns += [co.max(0),co.mean(0),raw,h[cand]@pooled,sem.max(0),sem.mean(0)]
        f=np.column_stack(columns).astype(np.float32);assert f.shape==(n,len(FEATURES)) and np.isfinite(f).all();feats.append(f)
        if labels:
            true=set(Y[b[j]].indices);yy=np.array([int(i in true) for i in cand],np.int8);labs.append(yy);weights.append(np.full(n,5/(5+len(true)),np.float32))
            cumulative=set()
            for k,t in enumerate(top):
                novel=set(t)-cumulative;recall.append({'query_id':int(allids[b[j]]),'source':NAMES[k],'candidate_count':len(t),'hits':len(set(t)&true),'new_candidates_in_source_order':len(novel),'new_hits_in_source_order':len(novel&true),'true_count':len(true)});cumulative.update(t)
            recall.append({'query_id':int(allids[b[j]]),'source':'union','candidate_count':n,'hits':int(yy.sum()),'true_count':len(true),'oracle_f1':2*min(5,int(yy.sum()))/(5+len(true))})
    np.save(folder/'X.npy',np.vstack(feats));np.save(folder/'candidates.npy',np.concatenate(candidates));np.save(folder/'groups.npy',np.array(groups,np.int32));np.save(folder/'query_rows.npy',b)
    if labels:np.save(folder/'y.npy',np.concatenate(labs));np.save(folder/'weights.npy',np.concatenate(weights));pd.DataFrame(recall).to_csv(folder/'recall.csv',index=False)
    save(folder/'complete.json',{'fingerprint':fingerprint,'fit_patients':len(a),'query_patients':len(b),'own_label_overlap':0,'outer_validation_label_overlap':0,'features':FEATURES,'topk':20,'positive_injection':False,'source':'all six models refitted on fit_ids, no historical checkpoints'});return folder

def arrays(folders):
    return {name:np.concatenate([np.load(f/(name+'.npy')) for f in folders]) for name in ['X','y','weights','candidates','groups','query_rows']}

def metrics(d,score):
    X,Y,*_=data();ptr=np.r_[0,np.cumsum(d['groups'])];pred=[];truth=[]
    for i,row in enumerate(d['query_rows']):
        a,b=ptr[i:i+2];order=np.argsort(-score[a:b],kind='stable')[:5];pred.append(d['candidates'][a:b][order].tolist());truth.append(Y[row].indices.tolist())
    return B.v3.v2.evaluate(pred,truth),pred

def grouped(d,score,split,name,source):
    result,pred=metrics(d,score);X,Y,*_=data();m=B.groups(X[source],X[d['query_rows']]);freq=np.asarray(X[source].sum(0)).ravel();m['lowfreq_any_lt20']=X[d['query_rows']][:,freq<20].getnnz(axis=1)>0
    out=[]
    for group,mask in {'all':np.ones(len(pred),bool),**m}.items():
        ix=np.flatnonzero(mask)
        if len(ix):out.append({'split':split,'model':name,'group':group,'patients':len(ix),**B.v3.v2.evaluate([pred[j] for j in ix],[Y[d['query_rows'][j]].indices.tolist() for j in ix])})
    return out
