"""Synthetic-only check of the original Cox estimator; not an empirical study result."""
import numpy as np
from legacy_week5.cox_core import CoxLoss, fit_cox, concordance
rng = np.random.default_rng(4762)
x = rng.normal(size=(120, 4))
event_time = rng.exponential(scale=np.exp(-0.6*x[:,0]+0.4*x[:,1]))
censor_time = rng.exponential(scale=2.0, size=len(x))
t = np.minimum(event_time, censor_time)
e = (event_time <= censor_time).astype(int)
loss = CoxLoss(x,t,e)
b = np.array([.1,-.2,.3,-.4]); ridge = np.full(4,.1)
f,g = loss.smooth(b,ridge)
h=1e-5
fd=np.array([(loss.smooth(b+h*v,ridge)[0]-loss.smooth(b-h*v,ridge)[0])/(2*h) for v in np.eye(4)])
np.testing.assert_allclose(g,fd,atol=1e-7,rtol=1e-6)
for lg in (0., .02):
    fit=fit_cox(x,t,e,np.ones(4,dtype=bool),groups=([0,1],[2,3]),lr=.1,lg=lg)
    assert fit['converged'],fit
    c,_=concordance(t,e,x@fit['beta'])
    assert 0<=c<=1
    print(f'Synthetic fit: group penalty={lg}, C-index={c:.3f}, converged={fit["converged"]}')
print('Synthetic gradient and optimization checks passed.')
