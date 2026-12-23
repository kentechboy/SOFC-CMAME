"""Monotone cumulative-reaction inversion at constant pressure."""
import numpy as np
from numpy.polynomial.legendre import leggauss
R=8.314462618
EA_CR=120000.

def qr_pressure_step(q0, feed, oxidation, activity, duration, order=20,
                     temperature=None, cooling=0., *, guard=True):
    q0, oxidation, activity, duration = np.broadcast_arrays(*[
        np.asarray(v, dtype=float) for v in (q0, oxidation, activity, duration)])
    if np.any(duration < 0) or np.any(activity < 0) or cooling < 0:
        raise ValueError('Duration, activity and cooling must be nonnegative')
    if feed < 0 or np.any(q0 < 0) or np.any(q0 > feed) or np.any(oxidation < 0) or np.any(1.5*q0-oxidation < -1e-12):
        raise ValueError('Reaction predictor starts outside the physical domain')
    answer = np.array(q0,dtype=float,copy=True,order='C')
    active = (q0 < feed) & (activity > 0) & (duration > 0)
    if not np.any(active):return answer
    if temperature is not None and temperature-cooling*feed <= 0:
        raise ValueError('Source thermal trajectory reaches a nonpositive temperature')
    ids = np.flatnonzero(active)
    q0, oxidation, activity, duration = [v.ravel()[ids] for v in (q0, oxidation, activity, duration)]
    remaining = feed-q0
    prefactor = remaining**.31/(activity*.31)
    nodes, weights = leggauss(order)
    u, weights = ((nodes+1)/2)[:,None], weights[:,None]
    def smooth(z, subset=slice(None)):
        qi, rem, ox = q0[subset], remaining[subset], oxidation[subset]
        with np.errstate(divide='ignore'):
            q = qi+rem*(-np.expm1(np.log1p(-z)/.31))
        total = feed+q
        hterm = 1.5*q-ox+(750/101325.)*total
        thermal = 1. if temperature is None else np.exp(EA_CR/R*(
            1/(temperature-cooling*q)-1/(temperature-cooling*qi)))
        return hterm**.39*total**.30*thermal
    def elapsed(z, subset=slice(None)):
        return prefactor[subset]*z*np.sum(weights*u*smooth(z*u**2,subset),axis=0)
    bound = prefactor*smooth(np.zeros_like(q0))*(1-64*np.finfo(float).eps)
    guarded = (duration < bound) if guard else np.zeros(len(q0),dtype=bool)
    full = np.full(len(q0),np.inf)
    if np.any(~guarded):full[~guarded]=elapsed(np.ones(np.count_nonzero(~guarded)),~guarded)
    finished = duration >= full
    answer.ravel()[ids[finished]]=feed
    keep=~finished
    if not np.any(keep):return answer
    ids=ids[keep]
    q0,oxidation,activity,duration,remaining,prefactor,bound,guarded,full=[
        v[keep] for v in (q0,oxidation,activity,duration,remaining,prefactor,bound,guarded,full)]
    lower=np.zeros_like(q0)
    upper=np.where(guarded,np.minimum(1.,np.nextafter(duration/bound,np.inf)),1.)
    z=np.where(guarded,upper,np.minimum(duration/np.maximum(full,1e-300),.95))
    for _ in range(70):
        residual=elapsed(z)-duration
        lower=np.where(residual<0,z,lower);upper=np.where(residual>=0,z,upper)
        if np.all(abs(residual)<=1e-10*np.maximum(duration,1e-12)):break
        candidate=z-residual/(prefactor*smooth(z))
        z=np.where((candidate>lower)&(candidate<upper),candidate,.5*(lower+upper))
    else:raise RuntimeError('Constant-pressure reaction inversion did not converge')
    with np.errstate(divide='ignore'):
        answer.ravel()[ids]=q0+remaining*(-np.expm1(np.log1p(-z)/.31))
    return answer
