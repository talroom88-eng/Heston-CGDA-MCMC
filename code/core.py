"""Separable P1/P2 quadrature with independently checked order and frequency tails.

All prices use K=1. Tolerances are numerical convergence criteria, not certified bounds.
"""
from functools import lru_cache
import numpy as np
from scipy.integrate import quad


def characteristic(u,t,mu,r=.04,q=0.,j=2):
    k,th,s,rho=mu
    a=.5 if j==1 else -.5
    b=k-rho*s if j==1 else k
    z=b-rho*s*1j*u
    d=np.sqrt(z*z-s*s*(2*a*1j*u-u*u))
    g=(z-d)/(z+d)
    ed=np.exp(-d*t)
    C=(r-q)*1j*u*t+k*th/s**2*((z-d)*t-2*np.log((1-g*ed)/(1-g)))
    D=(z-d)/s**2*(1-ed)/(1-g*ed)
    return C,D


@lru_cache(maxsize=128)
def rule(cutoff,order,panel=60.):
    n=int(round(cutoff/panel))
    if n<1 or abs(n*panel-cutoff)>1e-9: raise ValueError('cutoff must be a panel multiple')
    z,w=np.polynomial.legendre.leggauss(order)
    u=(np.arange(n)[:,None]*panel+.5*panel*(z+1)).ravel()
    weights=np.tile(.5*panel*w,n)
    return u,weights


@lru_cache(maxsize=128)
def fourier(x_tuple,cutoff,order):
    u,w=rule(cutoff,order)
    return np.exp(1j*np.outer(u,np.array(x_tuple)))/(1j*u[:,None]*np.pi)


def surface(v,x,t,mu,r=.04,q=0.,cutoff=960.,order=24,kind='put',raw=False):
    v=np.asarray(v);x=np.asarray(x)
    if t<=0:
        payoff=np.maximum(1-np.exp(x),0) if kind=='put' else (x>0).astype(float)
        return np.tile(payoff,(len(v),1))
    u,w=rule(float(cutoff),int(order));E=fourier(tuple(x),float(cutoff),int(order))
    ps=[]
    for j in ([2] if kind=='digital' else [1,2]):
        C,D=characteristic(u,t,mu,r,q,j)
        ps.append(.5+np.real((w[None,:]*np.exp(C[None,:]+v[:,None]*D[None,:]))@E))
    if kind=='digital':
        value=np.exp(-r*t)*ps[0]
        return value if raw else np.clip(value,0,np.exp(-r*t))
    value=np.exp(-r*t)*(1-ps[1])-np.exp(x-q*t)[None,:]*(1-ps[0])
    return value if raw else np.maximum(value,0)


def converged_surface(v,x,t,mu,r=.04,q=0.,tol=2e-8,kind='put',max_cutoff=3840.):
    if t<=0:return surface(v,x,t,mu,r,q,kind=kind),dict(cutoff=0,order=0,order_difference=0.,tail_difference=0.)
    previous=surface(v,x,t,mu,r,q,120.,24,kind,True)
    cutoff=240.
    while cutoff<=max_cutoff:
        low=surface(v,x,t,mu,r,q,cutoff,24,kind,True)
        high=surface(v,x,t,mu,r,q,cutoff,48,kind,True)
        eo=float(np.max(np.abs(high-low)));et=float(np.max(np.abs(high-previous)))
        if eo<=tol and et<=tol:
            if kind=='put': answer=np.maximum(high,0)
            else: answer=np.clip(high,0,np.exp(-r*t))
            return answer,dict(cutoff=cutoff,order=48,order_difference=eo,tail_difference=et,raw_minimum=float(high.min()))
        previous=high;cutoff*=2
    raise RuntimeError(f'Fourier convergence failed: order={eo}, tail={et}, t={t}, mu={mu}')


def independent_point(v,x,t,mu,r=.04,q=0.,kind='put'):
    """Adaptive integration over [0,infinity), a separate integration path."""
    ps=[];errs=[]
    for j in ([2] if kind=='digital' else [1,2]):
        def f(u):
            C,D=characteristic(u,t,mu,r,q,j)
            return float(np.real(np.exp(C+D*v+1j*u*x)/(1j*u)))
        integral,err=quad(f,0,np.inf,epsabs=2e-10,epsrel=2e-10,limit=600)
        ps.append(.5+integral/np.pi);errs.append(err)
    value=np.exp(-r*t)*ps[0] if kind=='digital' else np.exp(-r*t)*(1-ps[1])-np.exp(x-q*t)*(1-ps[0])
    return float(value),errs
