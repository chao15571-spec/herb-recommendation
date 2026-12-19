import os
for k in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]: os.environ[k]="2"
import json,random,time,gc,hashlib,warnings
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
import data_io as v1,traditional
v3=SimpleNamespace(v2=traditional)
OUT=Path(__file__).resolve().parents[1]/"outputs"
BASE={"kind":"mlp","alpha":1.,"dropout":.2,"lr":.001,"weight_decay":.0001,"batch_size":256,"hidden":256}
class Model(nn.Module):
    def __init__(self,inputs,outputs,spec):
        super().__init__();self.net=nn.Sequential(nn.Linear(inputs,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,outputs))
        self.kind=spec['kind']
        if self.kind=='residual':self.linear=nn.Linear(inputs,outputs,bias=False);nn.init.zeros_(self.linear.weight)
    def forward(self,x):
        z=self.net(x)
        return z+self.linear(x) if self.kind=='residual' else z

def infer(m,q):
    m.eval();scores=np.empty((q.shape[0],m.net[-1].out_features),np.float32)
    with torch.inference_mode():
        for j in range(0,q.shape[0],512):scores[j:j+512]=torch.sigmoid(m(torch.from_numpy(q[j:j+512].toarray().astype(np.float32)))).numpy()
    return scores

def load_predict(path,q):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    spec=ck.get('spec',BASE);m=Model(ck['input_dim'],ck['output_dim'],spec);m.load_state_dict(ck['state_dict']);return infer(m,q)

def train(x,y,q,spec,seed,epochs,tag,truth=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    counts=torch.from_numpy(np.asarray(y.sum(axis=1)).ravel().astype(np.float32));w=5/(5+counts);w/=w.mean()
    m=Model(x.shape[1],y.shape[1],spec)
    prior=np.clip(np.asarray(y.mean(axis=0)).ravel(),1e-5,1-1e-5)
    with torch.no_grad():m.net[-1].bias.copy_(torch.from_numpy(np.log(prior/(1-prior)).astype(np.float32)))
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);bce=nn.BCEWithLogitsLoss(reduction='none');history=[];start=time.perf_counter();ranking_scale=None
    lam=spec.get('rank_lambda',0.)
    if lam:assert (counts>0).all() and (counts<y.shape[1]).all()
    for epoch in range(1,epochs+1):
        m.train();perm=torch.randperm(x.shape[0]);total=0.;total_bce=0.;total_rank=0.
        for j in range(0,x.shape[0],256):
            ti=perm[j:j+256];ix=ti.numpy();xb=torch.from_numpy(x[ix].toarray().astype(np.float32));yb=torch.from_numpy(y[ix].toarray().astype(np.float32))
            opt.zero_grad(set_to_none=True);z=m(xb);bce_part=(bce(z,yb).mean(dim=1)*w[ti]).mean();loss=bce_part
            if lam:
                # Unobserved items are sampled ranking candidates, not clinical contraindications.
                positive=torch.multinomial(yb,1)
                negative=torch.randint(y.shape[1],(len(ix),4))
                invalid=yb.gather(1,negative)>0
                while invalid.any():
                    negative[invalid]=torch.randint(y.shape[1],(int(invalid.sum()),));invalid=yb.gather(1,negative)>0
                rank_per_patient=nn.functional.softplus(z.gather(1,negative)-z.gather(1,positive)).mean(dim=1)
                raw_rank=(rank_per_patient*w[ti]).mean()
                if ranking_scale is None:ranking_scale=float((bce_part.detach()/raw_rank.detach().clamp_min(1e-8)).item())
                loss=bce_part+lam*ranking_scale*raw_rank
                total_rank+=raw_rank.item()*len(ix)
            total_bce+=bce_part.item()*len(ix)
            assert torch.isfinite(loss);loss.backward();opt.step();total+=loss.item()*len(ix)
        row={'run':tag,'epoch':epoch,'seed':seed,'train_loss':total/x.shape[0]}
        if lam:row.update({'bce_loss':total_bce/x.shape[0],'bpr_raw_loss':total_rank/x.shape[0],'bpr_scale':ranking_scale,'rank_lambda':lam})
        if truth is not None:row.update(v3.metric(infer(m,q),truth,np.asarray(y.sum(axis=0)).ravel()))
        history.append(row);print(json.dumps(row),flush=True)
    history_path=OUT/('ranking_history.csv' if lam else 'training_history.csv')
    pd.DataFrame(history).to_csv(history_path,mode='a',header=not history_path.exists(),index=False)
    ck={'state_dict':{k:v.detach().clone() for k,v in m.state_dict().items()},'spec':spec,'seed':seed,'epochs':epochs,'input_dim':x.shape[1],'output_dim':y.shape[1]}
    if lam:ck['ranking_scale']=ranking_scale
    s=infer(m,q);del m;gc.collect();return ck,s,{'seconds':time.perf_counter()-start,'history':history}

def signatures(x):return [tuple(x[i].indices.tolist()) for i in range(x.shape[0])]

def groups(trainx,q):
    known=set(signatures(trainx));seen=np.array([s in known for s in signatures(q)])
    few=np.asarray(q.getnnz(axis=1))<=1
    return {'seen':seen,'unseen':~seen,'symptoms_le1':few,'symptoms_ge2':~few}
