import os
for k in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]: os.environ[k]="2"
import json,random,time,gc,hashlib,warnings
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import ast
from metrics import evaluate,self_test
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"
DATA=ROOT/"data"
def load():
    frames={n:pd.read_csv(DATA/(n+'.csv')) for n in ['user_features','items','symptoms','train_interactions','test']}
    u,it,sy,inter,te=[frames[n] for n in ['user_features','items','symptoms','train_interactions','test']]
    for f in frames.values():assert not f.isna().any().any()
    for f,col in [(u,'user_id'),(it,'item_id'),(sy,'symptom_id'),(te,'user_id')]:
        assert f[col].is_unique and pd.api.types.is_integer_dtype(f[col])
    assert pd.api.types.is_integer_dtype(inter.user_id) and pd.api.types.is_integer_dtype(inter.item_id)
    assert set(inter.user_id)<=set(u.user_id) and set(inter.item_id)<=set(it.item_id)
    train_ids=np.array(sorted(inter.user_id.unique()),dtype=np.int64)
    assert not set(train_ids)&set(te.user_id), 'Train/test patients overlap; reconsider split'
    all_ids=np.r_[train_ids,te.user_id.to_numpy()]; assert len(set(all_ids))==len(all_ids)
    iid=np.array(sorted(it.item_id),dtype=np.int64); sid=np.array(sorted(sy.symptom_id),dtype=np.int64)
    im={int(v):i for i,v in enumerate(iid)};sm={int(v):i for i,v in enumerate(sid)};um={int(v):i for i,v in enumerate(all_ids)}
    feature={}
    duplicates=0
    for f in [u,te]:
        for uid,s in zip(f.user_id,f.symptom_ids):
            v=ast.literal_eval(s); assert isinstance(v,list) and all(type(x)==int for x in v)
            assert set(v)<=set(sm)
            if int(uid) in feature:assert feature[int(uid)]==set(v)
            feature[int(uid)]=set(v)
    rr=[];cc=[]
    for uid,row in um.items():
        assert uid in feature
        for s in sorted(feature[uid]):rr.append(row);cc.append(sm[s])
    X=csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=(len(all_ids),len(sid)))
    duplicates=int(inter.duplicated(['user_id','item_id']).sum())
    Y=csr_matrix((np.ones(len(inter),np.float32),([um[int(v)] for v in inter.user_id],[im[int(v)] for v in inter.item_id])),shape=(len(all_ids),len(iid)))
    Y.data[:]=1
    report={'train_patients':len(train_ids),'test_patients':len(te),'user_features_rows':len(u),'items':len(iid),'symptoms':len(sid),'interaction_rows':len(inter),'duplicate_interactions_collapsed':duplicates,
            'train_test_id_overlap':len(set(train_ids)&set(te.user_id)), 'test_ids_in_user_features':len(set(te.user_id)&set(u.user_id)),
            'unlabelled_user_features':len(set(u.user_id)-set(train_ids)), 'empty_symptom_patients':int(np.sum(X.getnnz(axis=1)==0)),'id_mapping':'sorted original IDs; submission maps item indices back to original IDs'}
    return X,Y,train_ids,te.user_id.to_numpy(),iid,report

def rank(scores,pop):
    # Positive model evidence first; training popularity fills missing/zero evidence.
    prior=np.argsort(-pop,kind='stable')
    result=[]
    for row in scores:
        order=np.argsort(-row,kind='stable'); chosen=[int(i) for i in order[:5] if row[i]>0]
        for i in prior:
            if len(chosen)==5:break
            if int(i) not in chosen:chosen.append(int(i))
        result.append(chosen)
    return result

def norm_scores(a):
    return a/np.maximum(a.max(axis=1,keepdims=True),1e-12)

def knn_fit(x,y,tfidf):
    idf=(np.log((1+x.shape[0])/(1+np.asarray(x.sum(axis=0)).ravel()))+1).astype(np.float32) if tfidf else np.ones(x.shape[1],np.float32)
    return normalize(x.multiply(idf).tocsr(),copy=False),y,idf
