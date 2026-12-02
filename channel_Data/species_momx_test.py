"""
Two focused tests. Run in the folder with the 14-column exports, paste the output.

  A. SPECIES -- does the molar-mass-gradient flux close it?
     COMSOL's Fick's law for CONCENTRATED species is
         j_i = -rho D_i grad(w_i) - rho w_i D_i grad(M_n)/M_n
     I had only the first term. For a binary H2/H2O the second is ~4x the
     first, because M_n swings between 18 and 2 g/mol. With
         grad(M_n)/M_n = M_n (1/M_H2 - 1/M_H2O) grad(Y)
     the whole flux is  j = -rho D G grad(Y),  G = 1 + Y M_n (1/M_H2 - 1/M_H2O).

  B. MOMENTUM-X -- fp.Fx did not close it (corr 0.10), so this prints the
     term magnitudes and tries a few structures to see what is missing.

    python species_momx_test.py
"""
import os, glob, re, sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np

M_H2O, M_H2, R_u, F = 0.018015, 0.002016, 8.314, 96485.0
eps_g, tor, del_c = 0.35, 3.0, 1e-6
TRIM = 3
COL = {'Fx':9, 'Fy':10, 'Dav':11, 'iv':12, 'Qm':13}   # your export layout

def load(p):
    for sk in range(0,6):
        try:
            d = np.loadtxt(p, skiprows=sk)
            if d.ndim==2 and d.shape[0]>100: return d
        except Exception: pass
    raise RuntimeError(p)

def to_grid(d):
    xr,yr = np.round(d[:,0],12), np.round(d[:,1],12)
    xs,ys = np.unique(xr), np.unique(yr)
    G = np.full((len(ys),len(xs),d.shape[1]), np.nan)
    G[np.searchsorted(ys,yr), np.searchsorted(xs,xr),:] = d
    for k in range(d.shape[1]):
        A=G[:,:,k]
        for j in range(len(ys)):
            m=np.isnan(A[j])
            if m.any() and not m.all(): A[j][m]=np.interp(np.flatnonzero(m),np.flatnonzero(~m),A[j][~m])
        for i in range(len(xs)):
            m=np.isnan(A[:,i])
            if m.any() and not m.all(): A[:,i][m]=np.interp(np.flatnonzero(m),np.flatnonzero(~m),A[:,i][~m])
        G[:,:,k]=A
    return xs,ys,G

dx = lambda f,xs,ys: np.gradient(f,xs,axis=1)
dy = lambda f,xs,ys: np.gradient(f,ys,axis=0)
core = lambda a: a[TRIM:-TRIM, TRIM:-TRIM]
rms  = lambda a: float(np.sqrt(np.nanmean(core(a)**2)))
def cor(a,b):
    a,b = core(a).ravel(), core(b).ravel()
    return float(np.corrcoef(a,b)[0,1])

files = sorted(glob.glob('2D_electrode_*.txt'),
               key=lambda f: float(re.search(r'_([\d.]+)\.txt',f).group(1)))
if not files: sys.exit("no files here")

print("="*90)
print("A. SPECIES -- residual / largest term, four flux forms")
print("="*90)
print(f"{'V':>9}{'plain Fick':>13}{'+ molar-mass':>14}{'D free':>10}{'D_fit/Dav':>11}"
      f"{'G_fit':>9}")
for f in files:
    V = float(re.search(r'_([\d.]+)\.txt',f).group(1))
    xs,ys,G = to_grid(load(f))
    u,v,p,Y,T = (G[...,i] for i in range(2,7))
    D  = G[...,COL['Dav']]; iv = G[...,COL['iv']]
    Mn  = 1/((Y/M_H2O)+((1-Y)/M_H2))
    rho = p*Mn/(R_u*T)
    Rw  = iv*M_H2O/(2*F)
    cnv = rho*(u*dx(Y,xs,ys)+v*dy(Y,xs,ys))
    Gm  = 1.0 + Y*Mn*(1/M_H2 - 1/M_H2O)          # molar-mass flux multiplier
    div = lambda C: dx(C*dx(Y,xs,ys),xs,ys)+dy(C*dy(Y,xs,ys),xs,ys)
    d0, d1 = div(rho*D), div(rho*D*Gm)
    rr = lambda r,t: rms(r)/max(rms(z) for z in t)
    # free scale on the plain-Fick diffusion
    a,b = core(d0).ravel(), core(cnv-Rw).ravel()
    s0 = a@b/(a@a)
    a1 = core(d1).ravel(); s1 = a1@b/(a1@a1)
    print(f"{V:>9.4f}{rr(cnv-d0-Rw,[d0,Rw,cnv]):>13.4f}{rr(cnv-d1-Rw,[d1,Rw,cnv]):>14.4f}"
          f"{rr(cnv-s0*d0-Rw,[s0*d0,Rw,cnv]):>10.4f}{s0:>11.3f}{s1:>9.3f}")
print("  'D free' fits a scale on the plain-Fick term; D_fit/Dav is that scale.")
print("  G_fit is the same scale fitted on the molar-mass form -- 1.0 means it is right.")
print(f"  mean G over the field is ~4.2 at Y~0.86")

print("\n" + "="*90)
print("B. MOMENTUM-X -- term magnitudes (RMS) and correlations")
print("="*90)
for f in files[::3]:
    V = float(re.search(r'_([\d.]+)\.txt',f).group(1))
    xs,ys,G = to_grid(load(f))
    u,v,p,Y,T = (G[...,i] for i in range(2,7))
    Fx, Fy, iv, Qm = (G[...,COL[k]] for k in ('Fx','Fy','iv','Qm'))
    Mn = 1/((Y/M_H2O)+((1-Y)/M_H2)); rho = p*Mn/(R_u*T)
    # recover mu/K directly from the y-momentum balance, which DOES close
    ay = core(u*0+v).ravel(); by = -core(dy(p,xs,ys)-Fy).ravel()
    muK = ay@by/(ay@ay)                     # = mu/K, no viscosity model needed
    print(f"\n  V = {V}    mu/K recovered from y-momentum = {muK:.5e}  "
          f"(-> K = mu/that)")
    dpx, dpy = dx(p,xs,ys), dy(p,xs,ys)
    terms = {'dp/dx':dpx, 'muK*u':muK*u, 'Fx':Fx,
             'inertia':rho*(u*dx(u,xs,ys)+v*dy(u,xs,ys))/eps_g**2,
             'Qm*u':Qm*u/eps_g**2}
    for k,t in terms.items(): print(f"      {k:<10}{rms(t):>12.4e}")
    res = dpx + muK*u - Fx
    print(f"      {'residual':<10}{rms(res):>12.4e}   "
          f"/max-term = {rms(res)/max(rms(t) for t in terms.values()):.4f}")
    print(f"      corr(-dp/dx, muK*u)        = {cor(-dpx, muK*u):+.4f}")
    print(f"      corr(-dp/dx + Fx, muK*u)   = {cor(-dpx+Fx, muK*u):+.4f}")
    print(f"      corr(residual, inertia)    = {cor(res, terms['inertia']):+.4f}")
    print(f"      corr(residual, Fx)         = {cor(res, Fx):+.4f}")
    print(f"      y-momentum residual/max    = "
          f"{rms(dpy+muK*v-Fy)/max(rms(dpy),rms(muK*v)):.4f}")
print("\n" + "="*90); print("PASTE EVERYTHING ABOVE BACK."); print("="*90)
