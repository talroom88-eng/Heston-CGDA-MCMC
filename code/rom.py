"""Quadrature-weighted L2 POD and validation-selected GELU coefficient regression."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf


def trapezoid_weights_1d(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, float)
    w = np.zeros_like(z)
    w[0] = 0.5 * (z[1] - z[0])
    w[-1] = 0.5 * (z[-1] - z[-2])
    if len(z) > 2:
        w[1:-1] = 0.5 * (z[2:] - z[:-2])
    return w


def trapezoid_weights_nonuniform(v: np.ndarray, x: np.ndarray) -> np.ndarray:
    wv = trapezoid_weights_1d(v)
    wx = trapezoid_weights_1d(x)
    return np.outer(wv, wx).ravel()


def build_1d_diff_operators(z: np.ndarray):
    n = len(z)
    D1 = np.zeros((n, n), float)
    D2 = np.zeros((n, n), float)
    for i in range(n):
        if i == 0:
            h1 = z[1] - z[0]
            h2 = z[2] - z[1]
            D1[i, 0] = -(2.0 * h1 + h2) / (h1 * (h1 + h2))
            D1[i, 1] = (h1 + h2) / (h1 * h2)
            D1[i, 2] = -h1 / (h2 * (h1 + h2))
            D2[i, :3] = [2.0 / (h1 * (h1 + h2)), -2.0 / (h1 * h2), 2.0 / (h2 * (h1 + h2))]
        elif i == n - 1:
            h1 = z[-1] - z[-2]
            h2 = z[-2] - z[-3]
            D1[i, -1] = (2.0 * h1 + h2) / (h1 * (h1 + h2))
            D1[i, -2] = -(h1 + h2) / (h1 * h2)
            D1[i, -3] = h1 / (h2 * (h1 + h2))
            D2[i, -3:] = [2.0 / (h2 * (h1 + h2)), -2.0 / (h1 * h2), 2.0 / (h1 * (h1 + h2))]
        else:
            hm = z[i] - z[i - 1]
            hp = z[i + 1] - z[i]
            D1[i, i - 1] = -hp / (hm * (hm + hp))
            D1[i, i] = (hp - hm) / (hm * hp)
            D1[i, i + 1] = hm / (hp * (hm + hp))
            D2[i, i - 1] = 2.0 / (hm * (hm + hp))
            D2[i, i] = -2.0 / (hm * hp)
            D2[i, i + 1] = 2.0 / (hp * (hm + hp))
    return D1, D2


def build_2d_diff_operators(v: np.ndarray, x: np.ndarray):
    Dv1, _ = build_1d_diff_operators(v)
    Dx1, Dxx1 = build_1d_diff_operators(x)
    return Dv1, Dx1, Dxx1


def build_l2_pod(snapshots,v,x,energy_tol=1e-6,rmax=20):
    """Quadrature-weighted L2 POD, computed with the method of snapshots."""
    S=np.asarray(snapshots,float);w=trapezoid_weights_nonuniform(v,x)
    F=S*np.sqrt(w)[None,:]
    lam,U=np.linalg.eigh(F@F.T);ids=np.argsort(lam)[::-1]
    s=np.sqrt(np.maximum(lam[ids],0));U=U[:,ids]
    keep=s>max(1e-14,s[0]*1e-9);s=s[keep];U=U[:,keep]
    if not len(s):raise ValueError('zero-rank snapshots')
    r=min(rmax,len(s));tail=np.cumsum(s[::-1]**2)[::-1]/sum(s*s)
    for k in range(1,r+1):
        if k==len(s) or tail[k]<=energy_tol:r=k;break
    phi=(S.T@U[:,:r])/s[None,:r]
    dv,dx,dxx=build_2d_diff_operators(v,x)
    return dict(Phi=phi,A=U[:,:r]*s[None,:r],s=s,r=r,weights=w,Dv1=dv,Dx1=dx,Dxx1=dxx,
                project_coeffs=lambda z:np.asarray(z)@(w[:,None]*phi))


def _gelu(z: np.ndarray) -> np.ndarray:
    return 0.5 * z * (1.0 + erf(z / np.sqrt(2.0)))


def _gelu_grad(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0))) + (z / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * z * z)


def train_mlp(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray,
                      col_weights: np.ndarray = None, seed: int = 42, hidden=(64, 64),
                      adam_epochs: int = 450, lr: float = 3e-3, lbfgs_max_iter: int = 160,
                      reg: float = 1e-7, input_bounds=None, sample_weights=None, val_sample_weights=None):
    rng = np.random.default_rng(seed)
    X_tr = np.asarray(X_tr, float)
    Y_tr = np.asarray(Y_tr, float)
    if X_va is None or Y_va is None:raise ValueError('independent validation data required')
    x_min = X_tr.min(axis=0) if input_bounds is None else np.array(input_bounds[0])
    x_max = X_tr.max(axis=0) if input_bounds is None else np.array(input_bounds[1])
    x_span = np.where((x_max - x_min) > 1e-12, x_max - x_min, 1.0)
    Xn = 2.0 * (X_tr - x_min) / x_span - 1.0
    Xvn=2.*(np.asarray(X_va)-x_min)/x_span-1.

    y_mean = Y_tr.mean(axis=0)
    y_std = np.where(Y_tr.std(axis=0) > 1e-12, Y_tr.std(axis=0), 1.0)
    Yn = (Y_tr - y_mean) / y_std
    Yvn=(np.asarray(Y_va)-y_mean)/y_std

    n_samples, d_in = Xn.shape
    d_out = Yn.shape[1]
    physical=np.ones(d_out) if col_weights is None else np.asarray(col_weights,float)
    if physical.shape!=(d_out,) or np.any(physical<=0):raise ValueError('invalid physical coefficient weights')
    w_col=physical*y_std**2
    w_col=w_col/w_col.sum()
    sw=np.ones(n_samples) if sample_weights is None else np.asarray(sample_weights)
    vsw=np.ones(len(Xvn)) if val_sample_weights is None else np.asarray(val_sample_weights)

    dims = [d_in] + list(hidden) + [d_out]
    shapes = []
    theta_list = []
    for l in range(len(dims) - 1):
        W = rng.normal(0.0, np.sqrt(2.0 / (dims[l] + dims[l + 1])), size=(dims[l], dims[l + 1]))
        b = np.zeros(dims[l + 1], float)
        shapes.append((W.shape, b.shape))
        theta_list.extend([W.ravel(), b.ravel()])
    theta = np.concatenate(theta_list)

    def unpack(th):
        params = []
        idx = 0
        for ws, bs in shapes:
            nw = int(np.prod(ws))
            nb = int(np.prod(bs))
            W = th[idx:idx + nw].reshape(ws)
            idx += nw
            b = th[idx:idx + nb].reshape(bs)
            idx += nb
            params.append((W, b))
        return params

    def loss_and_grad(th, X_b=Xn, Y_b=Yn):
        params = unpack(th)
        acts = [X_b]
        zs = []
        h = X_b
        for l, (W, b) in enumerate(params):
            z = h @ W + b
            zs.append(z)
            h = _gelu(z) if l < len(params) - 1 else z
            acts.append(h)
        diff = (acts[-1] - Y_b) * np.sqrt(w_col)[None, :]
        loss = 0.5 * np.mean(sw*np.sum(diff ** 2, axis=1)) + 0.5 * reg * np.sum(th ** 2)
        delta = (acts[-1] - Y_b) * w_col[None, :] *sw[:,None]/ len(X_b)
        grads = []
        for l in range(len(params) - 1, -1, -1):
            W, _ = params[l]
            dW = acts[l].T @ delta
            db = np.sum(delta, axis=0)
            grads.append((dW, db))
            if l > 0:
                delta = (delta @ W.T) * _gelu_grad(zs[l - 1])
        grads.reverse()
        g_vec = np.concatenate([np.concatenate([dW.ravel(), db.ravel()]) for dW, db in grads]) + reg * th
        return float(loss), g_vec

    # Phase 1: Cosine-Annealed Adam
    m = np.zeros_like(theta)
    v_adam = np.zeros_like(theta)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    best_th = theta.copy()
    best_loss = np.inf
    history=[];best_stage='initial';best_epoch=0
    def validation(th):
        h=Xvn
        params=unpack(th)
        for l,(W,b) in enumerate(params):
            z=h@W+b;h=_gelu(z) if l<len(params)-1 else z
        return float(.5*np.mean(vsw*np.sum((h-Yvn)**2*w_col,axis=1)))
    def checkpoint(th,stage,epoch):
        nonlocal best_loss,best_th,best_stage,best_epoch
        vl=validation(th)
        history.append({'stage':stage,'iteration':int(epoch),'validation_loss':vl})
        if vl<best_loss:best_loss=vl;best_th=th.copy();best_stage=stage;best_epoch=epoch
    checkpoint(theta,'initial',0)
    for ep in range(1, adam_epochs + 1):
        loss_val, g = loss_and_grad(theta)
        m = beta1 * m + (1.0 - beta1) * g
        v_adam = beta2 * v_adam + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** ep)
        v_hat = v_adam / (1.0 - beta2 ** ep)
        lr_t = 1e-5 + 0.5 * (lr - 1e-5) * (1.0 + np.cos(np.pi * ep / adam_epochs))
        theta -= lr_t * m_hat / (np.sqrt(v_hat) + eps)
        if ep%10==0 or ep==adam_epochs:checkpoint(theta,'adam',ep)

    # Phase 2: Analytical-Jacobian L-BFGS-B
    count=[0]
    def callback(th):
        count[0]+=1
        checkpoint(th,'lbfgs',count[0])
    res = minimize(loss_and_grad, best_th, method="L-BFGS-B", jac=True,callback=callback,
                   options={"maxiter": lbfgs_max_iter, "ftol": 1e-13, "gtol": 1e-9,'maxcor':20})
    checkpoint(res.x,'lbfgs_final',int(res.nit))
    return {
        "theta": best_th,
        "shapes": shapes,
        "x_min": x_min,
        "x_span": x_span,
        "y_mean": y_mean,
        "y_std": y_std,
        'history':history,'best_validation_loss':best_loss,'best_stage':best_stage,'best_iteration':int(best_epoch),
        'optimizer_success':bool(res.success),'optimizer_message':str(res.message),'optimizer_iterations':int(res.nit),
        'seed':seed,'effective_standardized_column_weights':w_col,
    }


def predict_mlp(bundle: dict, X_q: np.ndarray) -> np.ndarray:
    X_q = np.asarray(X_q, float)
    Xn = 2.0 * (X_q - bundle["x_min"]) / bundle["x_span"] - 1.0
    th = bundle["theta"]
    idx = 0
    h = Xn
    shapes = bundle["shapes"]
    for l, (ws, bs) in enumerate(shapes):
        nw = int(np.prod(ws))
        nb = int(np.prod(bs))
        W = th[idx:idx + nw].reshape(ws)
        idx += nw
        b = th[idx:idx + nb].reshape(bs)
        idx += nb
        z = h @ W + b
        h = _gelu(z) if l < len(shapes) - 1 else z
    return h * bundle["y_std"] + bundle["y_mean"]
