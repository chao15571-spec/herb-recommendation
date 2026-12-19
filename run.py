"""Frozen classifier only. No parameter search and no automatic uploads."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import sys,argparse,json,hashlib,ast,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import ranking as P
import numpy as np,pandas as pd,torch,lightgbm as lgb
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

PARAMS=dict(n_estimators=200,learning_rate=.05,num_leaves=15,max_depth=4,
            min_child_samples=100,reg_lambda=2,n_jobs=2,verbosity=-1,
            random_state=42,deterministic=True,force_col_wise=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def check_csv(path):
    df=pd.read_csv(path);test=pd.read_csv(P.B.v1.DATA/'test.csv');items=pd.read_csv(P.B.v1.DATA/'items.csv')
    assert list(df)==['user_id','item_ids'] and len(df)==len(test)==6753
    assert not df.isna().any().any() and df.user_id.is_unique and np.array_equal(df.user_id,test.user_id)
    valid=set(items.item_id)
    for s in df.item_ids:
        v=ast.literal_eval(s)
        assert isinstance(v,list) and len(v)==len(set(v))==5 and all(type(i)==int and i in valid for i in v)
    return {'status':'PASS','rows':len(df),'sha256':sha(path)}
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=ROOT/'data')
    ap.add_argument('--output-dir',type=Path,default=ROOT/'outputs/run1')
    ap.add_argument('--mode',choices=['check','train','validate'],default='check')
    ap.add_argument('--split',choices=['main','block','third'],default='main')
    ap.add_argument('--csv',type=Path,help='check an existing final submission')
    args=ap.parse_args();P.B.v1.DATA=args.data_dir.resolve()
    if args.csv:print(json.dumps(check_csv(args.csv),ensure_ascii=False));return
    P.OUT=args.output_dir.resolve();P.OUT.mkdir(parents=True,exist_ok=True)
    X,Y,ids,tids,items,*_=P.data();assert len(ids)==27012 and len(tids)==6753 and X.shape[1]==390 and len(items)==805
    files=list((ROOT/'src').glob('*.py'))+list((ROOT/'assets').glob('*.npz'))+[ROOT/'run.py']+list(P.B.v1.DATA.glob('*.csv'))
    state={'scope':args.split if args.mode=='validate' else 'official_full','parameters':PARAMS,'features':P.FEATURES,'seed':42,'folds':3,'topk':20,'mlp_epochs':17,'tower_epochs':25,
           'inputs':{str(p.resolve()):sha(p) for p in sorted(files)}}
    manifest=P.OUT/'run_manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text(encoding='utf-8'))==state,'Inputs changed. Use a NEW output directory.'
    else:P.save(manifest,state)
    from metrics import self_test
    print('CHECK PASS',X.shape,Y.shape,self_test(),flush=True)
    if args.mode=='check':return
    if args.mode=='validate':
        sp=pd.read_csv(ROOT/'splits'/(args.split+'.csv')).set_index('user_id').loc[ids].split.to_numpy()
        a=np.flatnonzero(sp=='train');b=np.flatnonzero(sp=='validation')
    else:a=np.arange(len(ids));b=np.arange(len(ids),len(ids)+len(tids))
    parts=[]
    for fold,(tr,ho) in enumerate(KFold(3,shuffle=True,random_state=42).split(a)):
        print('OOF',fold,'fit',len(tr),'query',len(ho),flush=True)
        parts.append(P.bundle(a[tr],a[ho],P.OUT/f'oof{fold}',b))
    train=P.arrays(parts)
    assert len(train['query_rows'])==len(a) and set(train['query_rows'])==set(a)
    folder=P.OUT/'query';P.bundle(a,b,folder,b,labels=args.mode=='validate')
    query={k:np.load(folder/(k+'.npy')) for k in ['X','groups','candidates','query_rows']}
    model=lgb.LGBMClassifier(**PARAMS);model.fit(train['X'],train['y'],sample_weight=train['weights'])
    modelpath=P.OUT/'classifier.txt';modelpath.write_text(model.booster_.model_to_string(),encoding='utf-8')
    score=model.booster_.predict(query['X']);loaded=lgb.Booster(model_str=modelpath.read_text(encoding='utf-8'))
    assert np.array_equal(score,loaded.predict(query['X']))
    # Keep the historical classifier_1.0 transformation, including tie behavior.
    ptr=np.r_[0,np.cumsum(query['groups'])];scaled=np.empty_like(score)
    for lo,hi in zip(ptr[:-1],ptr[1:]):
        v=score[lo:hi];scaled[lo:hi]=(v-v.min())/max(v.max()-v.min(),1e-8)
    if args.mode=='validate':
        pd.DataFrame(P.grouped(query,scaled,args.split,'classifier_1.0',a)).to_csv(P.OUT/'validation_results.csv',index=False)
    else:
        pred=[items[query['candidates'][lo:hi][np.argsort(-scaled[lo:hi],kind='stable')[:5]]].tolist() for lo,hi in zip(ptr[:-1],ptr[1:])]
        path=P.OUT/'submission_v10_classifier.csv'
        pd.DataFrame({'user_id':tids,'item_ids':[json.dumps(v,separators=(',',':')) for v in pred]}).to_csv(path,index=False,encoding='utf-8')
        P.save(P.OUT/'csv_acceptance.json',check_csv(path))
        print('SAVED',path,sha(path),flush=True)
    # Detect any source CSV mutation during execution.
    for p in P.B.v1.DATA.glob('*.csv'):assert sha(p)==state['inputs'][str(p.resolve())]
    P.save(P.OUT/'completed.json',{'model_reload':'PASS','mode':args.mode,'training_queries':len(a),'oof_candidate_rows':len(train['X']),'features':len(P.FEATURES),'query_rows':len(b)})
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');torch.set_num_threads(2);torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):main()
