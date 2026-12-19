"""PPT slide 7: mean_u 2*|R_u & G_u|/(5+|G_u|)."""
import numpy as np

def evaluate(predictions, truth):
    assert len(predictions)==len(truth)>0
    hits=np.array([len(set(p)&set(g)) for p,g in zip(predictions,truth)],dtype=float)
    sizes=np.array([len(set(g)) for g in truth],dtype=float)
    assert all(len(p)==5 and len(set(p))==5 for p in predictions)
    precision=float(np.mean(hits/5))
    recall=float(np.mean(np.divide(hits,sizes,out=np.zeros_like(hits),where=sizes>0)))
    return {'precision_at5':precision,'recall_at5':recall,
            'f1_at5':float(np.mean(2*hits/(5+sizes))),
            'f1_harmonic_macro_pr':2*precision*recall/(precision+recall) if precision+recall else 0.}

def self_test():
    r=evaluate([[0,1,2,3,4],[0,1,2,3,4]],[[0,1],[0,5,6,7,8,9]])
    assert np.isclose(r['precision_at5'],.3)
    assert np.isclose(r['recall_at5'],(1+1/6)/2)
    assert np.isclose(r['f1_at5'],(4/7+2/11)/2)
    assert evaluate([[0,1,2,3,4]],[[9]])['f1_at5']==0
    assert evaluate([[0,1,2,3,4]],[[0,1,2,3,4]])['f1_at5']==1
    return r
