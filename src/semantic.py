import os
for k in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]: os.environ[k]="2"
import json,random,time,gc,hashlib,warnings
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import mlp as old
OUT=Path(__file__).resolve().parents[1]/"outputs"
class Model(nn.Module):
    def __init__(self,kind,d,herbs):
        super().__init__();self.kind=kind;self.register_buffer('herbs',torch.from_numpy(herbs.copy()))
        ins=herbs.shape[1] if kind=='semantic_mlp' else d if kind=='id_tower' else d+herbs.shape[1]
        if 'tower' not in kind:self.net=nn.Sequential(nn.Linear(ins,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,len(herbs)))
        else:
            self.patient=nn.Sequential(nn.Linear(ins,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,64))
            self.item=nn.Embedding(len(herbs),32);self.item_projection=nn.Linear(32+(herbs.shape[1] if kind=='semantic_tower' else 0),64)
            self.bias=nn.Parameter(torch.zeros(len(herbs)))
    def forward(self,x,s):
        features=s if self.kind=='semantic_mlp' else x if self.kind=='id_tower' else torch.cat([x,s],1)
        if 'tower' not in self.kind:return self.net(features)
        it=self.item.weight
        if self.kind=='semantic_tower':it=torch.cat([it,self.herbs],1)
        return self.patient(features)@self.item_projection(it).T/8+self.bias

def infer(m,x,s,scale):
    m.eval();out=np.empty((x.shape[0],len(m.herbs)),np.float32)
    with torch.inference_mode():
        for j in range(0,len(s),256):out[j:j+256]=torch.sigmoid(m(torch.from_numpy(x[j:j+256].toarray()),torch.from_numpy(s[j:j+256]*scale))).numpy()
    return out

def fit(x,y,s,q,qs,herbs,kind,epochs,tag,truth=None):
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    scale=float(np.sqrt(x.getnnz()/x.shape[0]/max(float(np.mean(np.sum(s*s,axis=1))),1e-8)))
    model=Model(kind,x.shape[1],herbs);prior=np.clip(np.asarray(y.mean(axis=0)).ravel(),1e-5,1-1e-5)
    with torch.no_grad():
        bias=model.bias if 'tower' in kind else model.net[-1].bias;bias.copy_(torch.from_numpy(np.log(prior/(1-prior))))
    counts=torch.from_numpy(np.asarray(y.sum(axis=1)).ravel());w=5/(5+counts);w/=w.mean()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);lossfn=nn.BCEWithLogitsLoss(reduction='none');outputs={};history=[]
    for ep in range(1,epochs+1):
        model.train();perm=torch.randperm(x.shape[0]);total=0.
        for j in range(0,x.shape[0],256):
            ti=perm[j:j+256];ix=ti.numpy();xb=torch.from_numpy(x[ix].toarray());sb=torch.from_numpy(s[ix]*scale);yb=torch.from_numpy(y[ix].toarray())
            opt.zero_grad(set_to_none=True);loss=(lossfn(model(xb,sb),yb).mean(1)*w[ti]).mean();assert torch.isfinite(loss);loss.backward();opt.step();total+=loss.item()*len(ix)
        row={'run':tag,'kind':kind,'epoch':ep,'loss':total/x.shape[0],'semantic_scale':scale}
        if truth is not None:row.update(old.v3.metric(infer(model,q,qs,scale),truth,np.asarray(y.sum(axis=0)).ravel()))
        history.append(row);print(json.dumps(row),flush=True)
        if ep in [17,25] or ep==epochs:
            ck={'state_dict':{k:v.detach().clone() for k,v in model.state_dict().items()},'kind':kind,'d':x.shape[1],'scale':scale,'epoch':ep}
            path=OUT/(tag+'_'+str(ep)+'.pt');torch.save(ck,path);outputs[ep]=infer(model,q,qs,scale)
    histpath=OUT/('full_history.csv' if truth is None else 'training_history.csv');pd.DataFrame(history).to_csv(histpath,mode='a',header=not histpath.exists(),index=False)
    return outputs

def loaded(path,x,s):
    ck=torch.load(path,map_location='cpu',weights_only=True);m=Model(ck['kind'],ck['d'],ck['state_dict']['herbs'].numpy());m.load_state_dict(ck['state_dict']);return infer(m,x,s,ck['scale'])
