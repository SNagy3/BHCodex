import pytest
import numpy as np
from bhcodex.physical_gap import audit
from bhcodex.paired_inference import experiments
def test_reciprocal_gap():
    rows=audit()
    assert max(x["tensor_difference"] for x in rows)<1e-9
    assert max(abs(x["radial_NEC_8pi"]) for x in rows)<1e-9
    for e in [-.01,.01]:
        t=[x["tangential_NEC_8pi"] for x in rows if x["e"]==e]
        assert min(t)<0<max(t)
def test_paired_inference():
    F=np.zeros((3,56));F[1]=.1;F[2]=.2
    H=F[[1]]+.03
    rows,cal,fam=experiments(F,H,[("schwarzschild",0),("hayward",.2),("bardeen",.3)],[("hayward",.5)])
    assert len(rows)==2*4*4*60
    assert len(cal)==8
    assert len(fam)==2*4*3*60
    assert all(not a["unique_correct"] or a["accepted_true"] for a in rows if a["kind"]=="known")
