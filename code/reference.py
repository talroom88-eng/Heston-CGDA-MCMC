"""Graded nine-point Heston FD with evolved v=0 boundary and residual-controlled LCP.

No global M-matrix or mesh-independent iteration claim is made for the mixed stencil.
The v=vmax boundary uses a homogeneous first-order Neumann closure.
"""
from dataclasses import dataclass,asdict
from collections import OrderedDict
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class Grid:
    nv:int=40
    nx:int=160
    vmax:float=1.
    xmin:float=-1.5
    xmax:float=1.5
    cx:float=.14
    cv:float=.08
    graded:bool=True


def mesh(g):
    if g.nv<3 or g.nx<4 or g.vmax<=0 or g.xmin>=0 or g.xmax<=0 or g.cx<=0 or g.cv<=0:
        raise ValueError('grid must straddle x=0 and contain at least 3 variance intervals')
    if not g.graded:return np.linspace(0,g.vmax,g.nv+1),np.linspace(g.xmin,g.xmax,g.nx+1)
    nl=int(round(g.nx*(-g.xmin)/(g.xmax-g.xmin)))
    if not 1<=nl<g.nx:raise ValueError('domain must straddle the strike')
    xl=-g.cx*np.sinh(np.linspace(np.arcsinh(-g.xmin/g.cx),0,nl+1))
    xr=g.cx*np.sinh(np.linspace(0,np.arcsinh(g.xmax/g.cx),g.nx-nl+1)[1:])
    v=g.cv*np.sinh(np.linspace(0,np.arcsinh(g.vmax/g.cv),g.nv+1))
    return v,np.r_[xl,xr]


def payoff(x):return np.maximum(1-np.exp(x),0.)


def derivative_weights(z,i):
    hm=z[i]-z[i-1];hp=z[i+1]-z[i]
    return np.array([-hp/(hm*(hm+hp)),(hp-hm)/(hm*hp),hm/(hp*(hm+hp))]),np.array([2/(hm*(hm+hp)),-2/(hm*hp),2/(hp*(hm+hp))])


class Operator:
    def __init__(self,mu,g=Grid(),r=.04,q=0.,kind='put',american=True,jump_size=.2):
        if kind not in ['put','call','digital','jump_put']:raise ValueError('unsupported contract')
        if american and kind not in ['put','jump_put']:raise ValueError('American obstacle supported for put and put with terminal digital only')
        if len(mu)!=4 or not np.isfinite(mu).all() or min(mu[:3])<=0 or abs(mu[3])>=1:
            raise ValueError('require kappa, theta, sigma > 0 and |rho| < 1')
        if not np.isfinite([r,q,jump_size]).all() or jump_size<0:raise ValueError('invalid rates or jump size')
        self.jump_size=jump_size
        self.mu=np.asarray(mu);self.g=g;self.r=r;self.q=q;self.kind=kind;self.american=american
        self.v,self.x=mesh(g);self.n=g.nv*(g.nx-1);self.boundary_terms=[]
        self.obstacle=np.tile(payoff(self.x[1:-1]),g.nv)
        rows=[];cols=[];vals=[]
        kappa,theta,sigma,rho=mu
        def add(row,j,i,a):
            if abs(a)<1e-25:return
            if j==g.nv:j=g.nv-1
            if i in [0,g.nx]:self.boundary_terms.append((row,i,a));return
            rows.append(row);cols.append(j*(g.nx-1)+i-1);vals.append(a)
        for j in range(g.nv):
            vv=self.v[j]
            for i in range(1,g.nx):
                row=j*(g.nx-1)+i-1
                dx,dxx=derivative_weights(self.x,i);bx=r-q-.5*vv
                # Use centered drift unless an axial off-diagonal would become negative.
                ax=.5*vv*dxx+bx*dx
                if min(ax[0],ax[2])<0:
                    dx=np.zeros(3)
                    if bx>=0:dx[1:]=[-1,1]/np.diff(self.x[i:i+2])[0]
                    else:dx[:2]=[-1,1]/np.diff(self.x[i-1:i+1])[0]
                    ax=.5*vv*dxx+bx*dx
                for di,a in zip([-1,0,1],ax):add(row,j,i+di,a)
                if j==0:
                    # Degenerate boundary PDE: U_tau=(r-q) U_x+kappa theta U_v-r U.
                    dv=self.v[1]-self.v[0]
                    add(row,0,i,-kappa*theta/dv-r);add(row,1,i,kappa*theta/dv)
                    continue
                dv,dvv=derivative_weights(self.v,j);bv=kappa*(theta-vv)
                av=.5*sigma*sigma*vv*dvv+bv*dv
                if min(av[0],av[2])<0:
                    dv=np.zeros(3)
                    if bv>=0:dv[1:]=[-1,1]/np.diff(self.v[j:j+2])[0]
                    else:dv[:2]=[-1,1]/np.diff(self.v[j-1:j+1])[0]
                    av=.5*sigma*sigma*vv*dvv+bv*dv
                for dj,a in zip([-1,0,1],av):add(row,j+dj,i,a)
                add(row,j,i,-r)
                # Mixed derivative uses central weights, independently of drift stabilization.
                cdx,_=derivative_weights(self.x,i);cdv,_=derivative_weights(self.v,j)
                for di,a in zip([-1,0,1],cdx):
                    for dj,b in zip([-1,0,1],cdv):add(row,j+dj,i+di,rho*sigma*vv*a*b)
        self.L=sparse.csr_matrix((vals,(rows,cols)),shape=(self.n,self.n))

    def boundary(self,i,t):
        if self.kind=='digital':return 0. if i==0 else np.exp(-self.r*t)
        if self.kind=='call':return 0. if i==0 else max(np.exp(self.x[-1]-self.q*t)-np.exp(-self.r*t),0.)
        if i==self.g.nx:return self.jump_size*np.exp(-self.r*t) if self.kind=='jump_put' else 0.
        if self.american:return float(payoff(self.x[:1])[0])
        return max(np.exp(-self.r*t)-np.exp(self.x[0]-self.q*t),0.)

    def source(self,t):
        c=np.zeros(self.n)
        for row,i,a in self.boundary_terms:c[row]+=a*self.boundary(i,t)
        return c

    def full(self,u,t):
        a=np.zeros((self.g.nv+1,self.g.nx+1));a[:-1,1:-1]=u.reshape(self.g.nv,self.g.nx-1)
        a[-1,1:-1]=a[-2,1:-1];a[:,0]=self.boundary(0,t);a[:,-1]=self.boundary(self.g.nx,t)
        return a


def time_grid(T,dt,outputs):
    if not np.isfinite([T,dt]).all() or T<0 or dt<=0:raise ValueError('invalid horizon or step')
    if not np.isfinite(outputs).all():raise ValueError('nonfinite output time')
    if any(t<0 or t>T+1e-12 for t in outputs):raise ValueError('output outside horizon')
    startup=np.linspace(0,min(T,2*dt),5)
    later=np.arange(2*dt+dt,T+1e-13,dt)
    return np.unique(np.round(np.r_[0,startup,later,outputs,T],13))


def solve(mu,g=Grid(),T=.25,dt=.0025,outputs=None,american=True,kind='put',tol=1e-8,maxiter=1000,method='iterated_split',r=.04,q=0.,jump_size=.2):
    if method not in ['iterated_split','policy']:raise ValueError('unknown LCP method')
    if tol<=0 or maxiter<1:raise ValueError('invalid tolerance or iteration limit')
    if outputs is None:outputs=[T]
    outputs=list(map(float,outputs));op=Operator(mu,g,r=r,q=q,kind=kind,american=american,jump_size=jump_size)
    initial=payoff(op.x[1:-1]) if kind in ['put','jump_put'] else np.maximum(np.exp(op.x[1:-1])-1,0.)
    if kind in ['digital','jump_put']:
        dig=(op.x[1:-1]>0).astype(float)
        for j,xj in enumerate(op.x[1:-1],1):
            left=(op.x[j-1]+xj)/2;right=(xj+op.x[j+1])/2
            if left<=0<=right:dig[j-1]=right/(right-left)
        initial=dig if kind=='digital' else initial+jump_size*dig
    u=np.tile(initial,g.nv);lam=np.zeros_like(u);saved={0.:op.full(u,0.)};logs=[]
    nodes=time_grid(T,dt,outputs);I=sparse.eye(op.n,format='csc');cache={};policy_cache=OrderedDict()
    for t0,t1 in zip(nodes[:-1],nodes[1:]):
        h=t1-t0;th=1. if t0<min(2*dt,T)-1e-12 else .5
        key=(round(h,12),th)
        if key not in cache:
            B=(I-th*h*op.L).tocsc();cache[key]=(B,splu(B))
        B,lu=cache[key];rhs=u+(1-th)*h*(op.L@u)+h*((1-th)*op.source(t0)+th*op.source(t1))
        if not american:
            u=lu.solve(rhs);nit=1;res=float(abs(B@u-rhs).max())
        else:
            for nit in range(1,maxiter+1):
                if method=='iterated_split':
                    ut=lu.solve(rhs+h*lam);gap=ut-h*lam
                    u=np.maximum(op.obstacle,gap);lam=np.maximum(0,(op.obstacle-gap)/h)
                    res=float(np.max(np.abs(np.minimum(u-op.obstacle,B@u-rhs))))
                    if res<=tol:break
                    continue
                if method!='policy':raise ValueError('unknown LCP method')
                # Optional independent Howard policy iteration for solver cross-checks.
                gap=u-op.obstacle;dual=B@u-rhs
                active=gap<=dual/B.diagonal()
                policy_key=(key,np.packbits(active).tobytes())
                if policy_key not in policy_cache:
                    A=(sparse.diags((~active).astype(float))@B+sparse.diags(active.astype(float))).tocsc()
                    policy_cache[policy_key]=splu(A)
                    if len(policy_cache)>12:policy_cache.popitem(last=False)
                else:policy_cache.move_to_end(policy_key)
                u=policy_cache[policy_key].solve(np.where(active,op.obstacle,rhs))
                res=float(np.max(np.abs(np.minimum(u-op.obstacle,B@u-rhs))))
                if res<=tol:break
            else:raise RuntimeError(f'LCP failed at {t1}: {res}')
        if not np.isfinite(u).all() or not np.isfinite(res):raise RuntimeError('nonfinite solution')
        if res>tol:raise RuntimeError(f'algebraic residual exceeds tolerance at {t1}: {res}')
        primal=float(max(0.,-(u-op.obstacle).min())) if american else 0.
        dual=float(max(0.,-(B@u-rhs).min())) if american else 0.
        logs.append({'tau':float(t1),'h':float(h),'theta':th,'iterations':nit,'lcp_or_linear_residual':res,'primal_violation':primal,'dual_violation':dual})
        for t in outputs:
            if abs(t-t1)<1e-11:saved[t]=op.full(u,t1)
    if T==0:saved[0.]=op.full(u,0.)
    if any(t not in saved for t in outputs):raise RuntimeError('requested time missing')
    return op,saved,logs
