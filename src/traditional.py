import os
for k in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]: os.environ[k]="2"
import json,random,time,gc,hashlib,warnings
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import data_io as v1
from metrics import evaluate
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
def weighted_labels(y):
    return y.multiply((5/(5+np.asarray(y.sum(axis=1)).ravel()))[:,None]).tocsr()

def cooc(x,y,q,alpha,f1weight):
    z=weighted_labels(y) if f1weight else y
    freq=np.asarray(x.sum(axis=0)).ravel()
    prior=np.asarray(z.mean(axis=0)).ravel()
    c=(x.T@z).toarray()
    c=(c+alpha*prior[None,:])/np.maximum(freq[:,None]+alpha,1)
    return np.asarray(q@c,dtype=np.float32)

def knn(x,y,q,k,f1weight,power):
    z=weighted_labels(y) if f1weight else y
    nx,_,idf=v1.knn_fit(x,y,True)
    from sklearn.preprocessing import normalize
    nq=normalize(q.multiply(idf).tocsr(),copy=False)
    out=np.empty((q.shape[0],y.shape[1]),np.float32)
    for start in range(0,q.shape[0],64):
        sim=(nq[start:start+64]@nx.T).toarray();n=len(sim)
        idx=np.argsort(-sim,axis=1,kind='stable')[:,:k]
        w=np.take_along_axis(sim,idx,axis=1)**power
        mat=csr_matrix((w.ravel(),(np.repeat(np.arange(n),idx.shape[1]),idx.ravel())),shape=(n,x.shape[0]))
        out[start:start+n]=(mat@z).toarray()
    return out

def logistic(x,y,q,c):
    # Independent binary logistic regressions; no positive class rebalancing.
    # Predict calibrated probabilities for cross-herb Top-5 comparability.
    yc=y.tocsc();coef=np.zeros((y.shape[1],x.shape[1]),np.float32);bias=np.zeros(y.shape[1],np.float32)
    problems=[]
    for j in range(y.shape[1]):
        target=yc[:,j].toarray().ravel().astype(np.int32)
        if target.min()==target.max():bias[j]=30 if target[0] else -30;continue
        m=LogisticRegression(C=c,solver='liblinear',max_iter=400,random_state=42,tol=1e-4)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always',ConvergenceWarning);m.fit(x,target)
        if ws:problems.append({'item_index':j,'warnings':[str(w.message) for w in ws]})
        coef[j]=m.coef_[0];bias[j]=m.intercept_[0]
        if j%200==0:print('logistic',c,'label',j,flush=True)
    assert not problems,problems
    out=np.empty((q.shape[0],y.shape[1]),np.float32)
    for start in range(0,q.shape[0],64):out[start:start+64]=expit(q[start:start+64]@coef.T+bias)
    return out
