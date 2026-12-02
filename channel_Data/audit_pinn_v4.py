"""
audit_pinn_v4.py  --  PARITY AUDIT between script_pinn_v4.py and the data.

This is NOT audit_export3.py again. audit_export3 asked "which equation form
matches COMSOL?" and normalised each residual by whatever its own largest term
was. That question is settled. This script asks a different one:

    If the network reproduced the COMSOL fields EXACTLY, what would each of
    script_pinn_v4.py's seven loss terms read?

So every residual here is computed with v4's exact formula AND divided by v4's
exact _rel() divisor -- same MOM_X_REF / MOM_Y_REF / CONT_REF / IV_REF /
SPEC_REF, same 0.05x-20x clamp; energy uses v4's fixed ENER_SCALE (v4 header
G). The output is therefore the LOSS
FLOOR: the number the live plot converges to when the PINN is perfect. Training
past it is fitting COMSOL's discretisation error.

It also reports, per equation:
  * the RAW residual in physical units, and the divisor, side by side
  * what fraction of points hit the clamp floor or cap  <-- this is the check
    that caught MOM_REF being 3.7x too small for mom-y
  * parity against COMSOL's own fp.res_u / res_v / res_p / ht.res_T / tcs.Res_w3
  * stencil sensitivity of the Brinkman viscous term, which is the one term
    whose finite-difference value is genuinely uncertain

Run it in the folder with the 38-column exports:

    python audit_pinn_v4.py

Columns 0-8 are read POSITIONALLY as x, y, u, v, p, w1(Y), T, phil, phis.
Everything from column 9 on is matched BY NAME from the header line.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import glob
import re
import sys

import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS -- these MUST match script_pinn_v4.py. If you change one there,
#  change it here, or this audit stops predicting your loss floor.
# ══════════════════════════════════════════════════════════════════════════════
M_H2O, M_H2 = 0.018015, 0.002016
R_u, F = 8.314462618, 96485.0

EPS_G   = 0.35            # eps_g_c
PERM    = 4.228e-12       # perm_c  == PERM_MOM
EPS_L   = 0.39            # eps_l_c
SIGMA_L = 2.8973 * EPS_L ** 1.5        # = we2.sigmaleffxx = 0.705734
SIGMA_S = 30175.0                      # sigma_c, no correction
QM_DOUBLE = 2.0                        # duplicated Reacting Flow coupling

# Species diffusivities: tortuosity model + Knudsen pore-wall (Bosanquet).
#     D_i = (eps/tau) / (1/D_BULK + 1/D_K,i),  D_K,i = (d_pore/3) sqrt(8RT/(pi M_i))
# i = H2O gives tcs.Dav_w1, i = H2 gives tcs.Df_w3xx -- same formula, only the
# molar mass in the Knudsen term changes. Both are checked in section 0.
TOR    = 3.0
D_BULK = 9.18e-4
D_PORE = 2 * EPS_G * 1e-6 / (3 * (1 - EPS_G))

# Every divisor is now the SUM OF ALL TERMS in its equation, not the source term
# alone. Dividing by the source made the denominator collapse at whichever wall
# the source vanishes at -- iv and Qh at the channel, darcy at the membrane --
# and a 2%-of-area band then carried up to 92% of the loss. See script_pinn_v4.
IV_REF    = 4.0e7          # only normalises the iv supervision, not a residual
CONT_REF  = 1.1e1          # |rho*div u| + |2*Qmass|
MOM_X_REF = 2.0e3          # |dp/dx| + |darcy| + |visc| + |Fx|
MOM_Y_REF = 1.25e5         # |dp/dy| + |darcy| + |visc| + |Fy|
CHG_REF   = 6.5e7          # |sigma*lap(phi)| + |iv|
SPEC_REF  = 1.65           # |div j3| + |conv| + |R_w3| + |Qmass*w3|
# Energy is NOT a relative residual any more (v4 header G): it is divided by the
# FIXED conduction scale k_eq*T_SCALE/Ly^2. Keep this equal to the value v4
# prints as "[normalisers] energy: fixed ENER_SCALE".
ENER_SCALE = 5.6811e8      # W/m^3, = 4.144 * 13.174 / (3.1e-4)^2
_LO, _HI  = 0.05, 20.0

BOUNDS = {                                   # (floor, cap) exactly as v4 clamps
    "cont":   (_LO * CONT_REF,  _HI * CONT_REF),
    "mom-x":  (_LO * MOM_X_REF, _HI * MOM_X_REF),
    "mom-y":  (_LO * MOM_Y_REF, _HI * MOM_Y_REF),
    "ionic":  (_LO * CHG_REF,   _HI * CHG_REF),
    "elec":   (_LO * CHG_REF,   _HI * CHG_REF),
    "species": (_LO * SPEC_REF, _HI * SPEC_REF),
    "energy": (ENER_SCALE,      ENER_SCALE),     # lo == hi: a fixed divisor
}
UNITS = {"cont": "kg/m3/s", "mom-x": "Pa/m", "mom-y": "Pa/m",
         "ionic": "A/m3", "elec": "A/m3", "species": "kg/m3/s",
         "energy": "W/m3"}
EQS = ["cont", "mom-x", "mom-y", "ionic", "elec", "species", "energy"]

# v4's loss weights, so the printed loss matches what DeepXDE reports
W = {"cont": 1.0, "mom-x": 1.0, "mom-y": 1.0, "ionic": 1.0,
     "elec": 1.0, "species": 1.0, "energy": 1.0}

TRIM = 4                  # edge rows/cols dropped before any statistic
FILEGLOB = "2D_electrode_*.txt"
EXCLUDE = [0.9573]        # v4 has INCLUDE_LOW = False; flagged, not dropped

np.seterr(all="ignore")


# ══════════════════════════════════════════════════════════════════════════════
#  IO AND GRID
# ══════════════════════════════════════════════════════════════════════════════
BASE = ["x", "y", "u", "v", "p", "Y", "T", "phil", "phis"]

ALIAS = {                          # canonical -> accepted header names
    "Fx": ["fp.Fx", "Fx"], "Fy": ["fp.Fy", "Fy"],
    "Df": ["tcs.Df_w3xx"], "Dfy": ["tcs.Df_w3yy"],
    "Dav": ["tcs.Dav_w1", "Dav"],
    "iv": ["we2.iv_h2gder1", "iv"], "Qm": ["fp.Qm", "Qm"],
    "mu": ["fp.mu"], "keq": ["ht.k_eqxx"], "keqy": ["ht.k_eqyy"],
    "Ceff": ["ht.porous.fluid.C_eff"],
    "Qh": ["we2.Qh"], "Qht": ["ht.Q"],
    "thx": ["ht.porous.fluid.thetaux"], "thy": ["ht.porous.fluid.thetauy"],
    "DHx": ["ht.porous.fluid.D_Hx"], "DHy": ["ht.porous.fluid.D_Hy"],
    "w3": ["w3"], "sigl": ["we2.sigmaleffxx"], "stab": ["fp.DFstab"],
    "Qmass": ["tcs.Qmass"], "Rw3": ["tcs.R_w3"],
    "res_u": ["fp.res_u"], "res_v": ["fp.res_v"], "res_p": ["fp.res_p"],
    "res_T": ["ht.res_T"], "res_w3": ["tcs.Res_w3"],
}


def read_file(path):
    with open(path, "r") as fh:
        first = fh.readline().strip().lstrip("#").strip()
    names = [t.strip() for t in re.split(r"\t|\s{2,}", first) if t.strip()]
    data = None
    for skip in range(0, 4):
        try:
            cand = np.loadtxt(path, skiprows=skip)
        except Exception:
            continue
        if cand.ndim == 2 and cand.shape[0] > 100:
            data = cand
            break
    if data is None:
        raise RuntimeError(f"cannot parse {path}")
    if len(names) != data.shape[1]:
        names = []
    return names, data


def diffusivities(T):
    """(D1, dlnD1/dT, D3, dlnD3/dT): H2O and H2 effective diffusivities."""
    f = EPS_G / TOR
    out = []
    for M in (M_H2O, M_H2):
        DK = (D_PORE / 3.0) * np.sqrt(8.0 * R_u * T / (np.pi * M))
        D = f / (1.0 / D_BULK + 1.0 / DK)
        out += [D, D / (f * DK) / (2.0 * T)]
    return out


def to_grid(data):
    xr = np.round(data[:, 0], 12)
    yr = np.round(data[:, 1], 12)
    xs, ys = np.unique(xr), np.unique(yr)
    G = np.full((len(ys), len(xs), data.shape[1]), np.nan)
    G[np.searchsorted(ys, yr), np.searchsorted(xs, xr), :] = data
    holes = float(np.isnan(G[:, :, 0]).mean())
    for k in range(data.shape[1]):
        A = G[:, :, k]
        for j in range(len(ys)):
            m = np.isnan(A[j])
            if m.any() and not m.all():
                A[j][m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), A[j][~m])
        for i in range(len(xs)):
            q = A[:, i]
            m = np.isnan(q)
            if m.any() and not m.all():
                q[m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), q[~m])
        G[:, :, k] = A
    return xs, ys, G, holes


# ══════════════════════════════════════════════════════════════════════════════
#  DERIVATIVES
#  First derivatives: np.gradient (2nd order, handles non-uniform spacing).
#  Second derivatives: the TIGHT 3-point non-uniform stencil, not np.gradient
#  applied twice. Applying np.gradient twice gives the [1,0,-2,0,1]/(4h^2)
#  stencil, which is spaced 2h and smooths far more than COMSOL's quadratic
#  basis -- that is most of why audit_export3's momentum-x reconstruction came
#  out 3.4x larger than fp.res_u. Both are computed here so the difference is
#  reported rather than hidden (see section 5).
# ══════════════════════════════════════════════════════════════════════════════
class Grid:
    def __init__(self, xs, ys):
        self.xs, self.ys = xs, ys
        self.hx = np.diff(xs)
        self.hy = np.diff(ys)

    def dx(self, f):
        return np.gradient(f, self.xs, axis=1)

    def dy(self, f):
        return np.gradient(f, self.ys, axis=0)

    def d2x(self, f):
        """3-point non-uniform second derivative along x."""
        out = np.zeros_like(f)
        h0 = self.hx[:-1][None, :]
        h1 = self.hx[1:][None, :]
        fm, f0, fp = f[:, :-2], f[:, 1:-1], f[:, 2:]
        out[:, 1:-1] = 2.0 / (h0 + h1) * ((fp - f0) / h1 - (f0 - fm) / h0)
        out[:, 0] = out[:, 1]
        out[:, -1] = out[:, -2]
        return out

    def d2y(self, f):
        out = np.zeros_like(f)
        h0 = self.hy[:-1][:, None]
        h1 = self.hy[1:][:, None]
        fm, f0, fp = f[:-2], f[1:-1], f[2:]
        out[1:-1] = 2.0 / (h0 + h1) * ((fp - f0) / h1 - (f0 - fm) / h0)
        out[0] = out[1]
        out[-1] = out[-2]
        return out

    def d2xy(self, f):
        return self.dy(self.dx(f))

    def d2x_wide(self, f):
        return self.dx(self.dx(f))

    def d2y_wide(self, f):
        return self.dy(self.dy(f))


def core(a):
    return a[TRIM:-TRIM, TRIM:-TRIM]


def rms(a):
    c = core(np.asarray(a, float)).ravel()
    c = c[np.isfinite(c)]
    return float(np.sqrt(np.mean(c ** 2))) if c.size else float("nan")


def cor(a, b):
    a = core(np.asarray(a, float)).ravel()
    b = core(np.asarray(b, float)).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def fit_scale(t, y):
    a = core(np.asarray(t, float)).ravel()
    b = core(np.asarray(y, float)).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or not np.any(a[m]):
        return float("nan")
    return float(a[m] @ b[m] / (a[m] @ a[m]))


def sci(v, w=13):
    if v is None or not np.isfinite(v):
        return " " * (w - 3) + "n/a"
    return f"{v:>{w}.4e}"


def num(v, w=10, p=5):
    if v is None or not np.isfinite(v):
        return " " * (w - 3) + "n/a"
    if v != 0 and (abs(v) >= 10 ** (w - p - 2) or abs(v) < 10 ** -(p + 1)):
        return f"{v:>{w}.2e}"
    return f"{v:>{w}.{p}f}"


# ══════════════════════════════════════════════════════════════════════════════
#  ONE VOLTAGE -> ALL SEVEN RESIDUALS, EXACTLY AS script_pinn_v4.py CODES THEM
# ══════════════════════════════════════════════════════════════════════════════
class Case:
    def __init__(self, path):
        self.path = path
        m = re.search(r"_([\d.]+)\.txt$", os.path.basename(path))
        self.V = float(m.group(1)) if m else float("nan")

        names, data = read_file(path)
        self.xs, self.ys, G, self.holes = to_grid(data)
        self.ny, self.nx = G.shape[0], G.shape[1]
        g = self.g = Grid(self.xs, self.ys)

        self.f = {k: G[:, :, i] for i, k in enumerate(BASE) if i < G.shape[2]}
        nmap = {nm: i for i, nm in enumerate(names)}
        self.c, self.missing = {}, []
        for key, al in ALIAS.items():
            hit = next((a for a in al if a in nmap), None)
            if hit is None:
                self.missing.append(key)
            else:
                self.c[key] = G[:, :, nmap[hit]]

        u, v, p, T, Y = (self.f[k] for k in ("u", "v", "p", "T", "Y"))
        w3 = self.c.get("w3", 1.0 - Y)

        # ── mixture density: v4 computes this from the network's p, Y, T ──────
        Mn = 1.0 / (Y / M_H2O + w3 / M_H2)
        rho = p * Mn / (R_u * T)
        self.rho = rho

        iv = self.c["iv"]
        mu = self.c.get("mu")
        Df = self.c.get("Df")
        keq = self.c.get("keq")
        Ceff = self.c.get("Ceff")
        Qh = self.c.get("Qh", self.c.get("Qht"))
        Fx = self.c.get("Fx", np.zeros_like(u))
        Fy = self.c.get("Fy", np.zeros_like(u))

        # ── derivatives ──────────────────────────────────────────────────────
        ux, uy = g.dx(u), g.dy(u)
        vx, vy = g.dx(v), g.dy(v)
        px, py = g.dx(p), g.dy(p)
        Tx, Ty = g.dx(T), g.dy(T)
        Yx, Yy = g.dx(Y), g.dy(Y)
        lapT = g.d2x(T) + g.d2y(T)
        lapY = g.d2x(Y) + g.d2y(Y)
        lapl = g.d2x(self.f["phil"]) + g.d2y(self.f["phil"])
        laps = g.d2x(self.f["phis"]) + g.d2y(self.f["phis"])
        uxx, uyy, uxy = g.d2x(u), g.d2y(u), g.d2xy(u)
        vxx, vyy, vxy = g.d2x(v), g.d2y(v), g.d2xy(v)

        # ── sources, exactly as v4 builds them from iv ────────────────────────
        Qmass = 0.5 * iv * (M_H2O - M_H2) / F         # tcs.Qmass, SINGLE
        src_mass = QM_DOUBLE * Qmass                  # fp.Qm
        R_w3 = -0.5 * M_H2 * iv / F                   # tcs.pec1.rc1.R_w3

        # ── the seven residuals ──────────────────────────────────────────────
        darcy_x = mu * u / PERM
        darcy_y = mu * v / PERM
        visc_x = -(2.0 * uxx + uyy + vxy) * mu / EPS_G
        visc_y = -(vxx + uxy + 2.0 * vyy) * mu / EPS_G

        # ── species diffusion: mixture-averaged flux + mass-conservation fix ──
        #   j_k' = -rho D_k (grad w_k + w_k grad ln Mn)
        #   j3   = j3' - w3 (j1' + j3')  =  K grad Y,
        #   K    = rho Mn (Y D3/M_H2O + w3 D1/M_H2)
        #   div j3 = K (lap Y + grad ln K . grad Y)
        # Written with ANALYTIC D1, D3 so it is term-for-term what the PINN codes.
        D1, g1, D3, g3 = diffusivities(T)
        self.D1, self.D3 = D1, D3
        a_M = 1.0 / M_H2O - 1.0 / M_H2
        Gs = Y * D3 / M_H2O + w3 * D1 / M_H2
        K_sp = rho * Mn * Gs
        dG_dY = D3 / M_H2O - D1 / M_H2
        dG_dT = Y * D3 / M_H2O * g3 + w3 * D1 / M_H2 * g1
        lnKx = px / p - Tx / T - 2.0 * Mn * a_M * Yx + (dG_dY * Yx + dG_dT * Tx) / Gs
        lnKy = py / p - Ty / T - 2.0 * Mn * a_M * Yy + (dG_dY * Yy + dG_dT * Ty) / Gs
        sp_diff = K_sp * (lapY + lnKx * Yx + lnKy * Yy)

        self.res = {
            "cont":    rho * (ux + vy) - src_mass,
            "mom-x":   px + darcy_x + visc_x - Fx,
            "mom-y":   py + darcy_y + visc_y - Fy,
            "ionic":   -SIGMA_L * lapl - iv,
            "elec":    -SIGMA_S * laps + iv,
            "species": sp_diff - rho * (u * Yx + v * Yy) - R_w3 + Qmass * w3,
            "energy":  Ceff * (u * Tx + v * Ty) - keq * lapT - Qh,
        }
        # v4's _rel() denominators: the SUM OF ALL TERMS in each equation
        cont_div = rho * (ux + vy)
        ion_cond = -SIGMA_L * lapl
        ele_cond = -SIGMA_S * laps
        sp_conv = -rho * (u * Yx + v * Yy)
        sp_mass = Qmass * w3
        en_conv = Ceff * (u * Tx + v * Ty)
        en_cond = -keq * lapT
        self.dom = {
            "cont":    np.abs(cont_div) + np.abs(src_mass),
            "mom-x":   (np.abs(px) + np.abs(darcy_x)
                        + np.abs(visc_x) + np.abs(Fx)),
            "mom-y":   (np.abs(py) + np.abs(darcy_y)
                        + np.abs(visc_y) + np.abs(Fy)),
            "ionic":   np.abs(ion_cond) + np.abs(iv),
            "elec":    np.abs(ele_cond) + np.abs(iv),
            "species": (np.abs(sp_diff) + np.abs(sp_conv)
                        + np.abs(R_w3) + np.abs(sp_mass)),
            "energy":  np.abs(en_conv) + np.abs(en_cond) + np.abs(Qh),
        }
        self.terms = {
            "cont":    {"rho*divu": rho * (ux + vy), "2*Qmass": src_mass},
            "mom-x":   {"dp/dx": px, "darcy": darcy_x, "viscous": visc_x, "Fx": Fx},
            "mom-y":   {"dp/dy": py, "darcy": darcy_y, "viscous": visc_y, "Fy": Fy},
            "ionic":   {"-sig_l*lap": -SIGMA_L * lapl, "iv": iv},
            "elec":    {"-sig_s*lap": -SIGMA_S * laps, "iv": iv},
            "species": {"diffusion": sp_diff,
                        "convection": -rho * (u * Yx + v * Yy),
                        "R_w3": R_w3, "Qmass*w3": Qmass * w3},
            "energy":  {"convection": Ceff * (u * Tx + v * Ty),
                        "conduction": -keq * lapT, "Qh": Qh},
        }
        # the wide-stencil viscous term, for the sensitivity report
        self.visc_wide_x = -(2.0 * g.d2x_wide(u) + g.d2y_wide(u) + vxy) * mu / EPS_G
        self.visc_x, self.visc_y = visc_x, visc_y
        self.darcy_x, self.darcy_y = darcy_x, darcy_y

    # -- v4's _rel, including the clamp ---------------------------------------
    def normalised(self, eq):
        lo, hi = BOUNDS[eq]
        return self.res[eq] / np.clip(self.dom[eq], lo, hi)

    def clamp_frac(self, eq):
        lo, hi = BOUNDS[eq]
        if lo == hi:                      # fixed divisor (energy): nothing clamps
            return 0.0, 0.0
        d = core(self.dom[eq])
        d = d[np.isfinite(d)]
        if d.size == 0:
            return float("nan"), float("nan")
        return float((d < lo).mean()), float((d > hi).mean())

    def loss(self, eq):
        n = core(self.normalised(eq)).ravel()
        n = n[np.isfinite(n)]
        return float(np.mean(n ** 2)) if n.size else float("nan")


# ══════════════════════════════════════════════════════════════════════════════
#  REPORT
# ══════════════════════════════════════════════════════════════════════════════
def s0_inventory(cases):
    print("=" * 100)
    print("0.  INVENTORY AND SANITY")
    print("=" * 100)
    c0 = cases[0]
    print(f"  files {len(cases)}   grid {c0.nx} x {c0.ny}   "
          f"holes filled {100*c0.holes:.2f}%")
    print(f"  V = " + ", ".join(f"{c.V:g}" for c in cases))
    if c0.missing:
        print(f"  MISSING columns: {', '.join(c0.missing)}")
    excl = [c.V for c in cases if any(abs(c.V - e) < 1e-6 for e in EXCLUDE)]
    if excl:
        print(f"  NOTE: V = {excl} is EXCLUDED from v4 training (INCLUDE_LOW=False).")
        print(f"        It is still audited below, marked with *.")
    c = cases[len(cases) // 2]
    checks = [
        ("T in 900-1400 K", 900 < core(c.f['T']).min() and core(c.f['T']).max() < 1400,
         f"{core(c.f['T']).min():.1f} .. {core(c.f['T']).max():.1f}"),
        ("w1 + w3 = 1", abs(rms(c.f['Y'] + c.c.get('w3', 1 - c.f['Y'])) - 1) < 2e-3,
         f"{rms(c.f['Y'] + c.c.get('w3', 1 - c.f['Y'])):.6f}"),
        (f"sigmaleff = {SIGMA_L:.5f}",
         'sigl' not in c.c or abs(rms(c.c['sigl'])/SIGMA_L - 1) < 0.02,
         f"{rms(c.c['sigl']):.6f}" if 'sigl' in c.c else "not exported"),
        ("fp.DFstab = 0", 'stab' not in c.c or rms(c.c['stab']) < 1e-6,
         f"{rms(c.c['stab']):.3e}" if 'stab' in c.c else "not exported"),
        ("D_H = 0", 'DHx' not in c.c or rms(c.c['DHx']) < 1e-9,
         f"{rms(c.c['DHx']):.3e}" if 'DHx' in c.c else "not exported"),
        ("thetau = u", 'thx' not in c.c or abs(fit_scale(c.f['u'], c.c['thx'])-1) < 0.02,
         f"{fit_scale(c.f['u'], c.c['thx']):.4f}" if 'thx' in c.c else "not exported"),
        ("D1 formula = tcs.Dav_w1",
         'Dav' not in c.c or abs(rms(c.c['Dav']) / rms(c.D1) - 1) < 0.01,
         f"{rms(c.c['Dav'])/rms(c.D1):.4f}" if 'Dav' in c.c else "not exported"),
        ("D3 formula = tcs.Df_w3xx",
         'Df' not in c.c or abs(rms(c.c['Df']) / rms(c.D3) - 1) < 0.01,
         f"{rms(c.c['Df'])/rms(c.D3):.4f}" if 'Df' in c.c else "not exported"),
        ("fp.Qm = 2 x tcs.Qmass",
         'Qm' not in c.c or abs(fit_scale(0.5*c.c['iv']*(M_H2O-M_H2)/F, c.c['Qm'])
                                - QM_DOUBLE) < 0.02,
         f"{fit_scale(0.5*c.c['iv']*(M_H2O-M_H2)/F, c.c['Qm']):.4f}"
         if 'Qm' in c.c else "not exported"),
    ]
    nbad = 0
    for lab, ok, det in checks:
        nbad += 0 if ok else 1
        print(f"      [{'PASS' if ok else 'FAIL'}] {lab:<24} {det}")
    if nbad:
        print(f"\n      *** {nbad} FAILED. Columns 0-8 are read POSITIONALLY as")
        print("      *** x, y, u, v, p, w1, T, phil, phis. Check the export order")
        print("      *** before reading anything below.")
    print()


def s1_terms(cases):
    print("=" * 100)
    print("1.  TERM MAGNITUDES (RMS, physical units) -- which term dominates each equation")
    print("=" * 100)
    c = cases[len(cases) // 2]
    print(f"  at V = {c.V:g}\n")
    for eq in EQS:
        parts = c.terms[eq]
        wide = max(len(k) for k in parts)
        line = "   ".join(f"{k}={rms(v):.3e}" for k, v in parts.items())
        print(f"  {eq:<9} [{UNITS[eq]:>8}]  {line}")
    print()


def s2_before_after(cases):
    print("=" * 100)
    print("2.  BEFORE AND AFTER v4's DIVISOR   (this is the loss floor)")
    print("=" * 100)
    for eq in EQS:
        lo, hi = BOUNDS[eq]
        window = (f"FIXED divisor {lo:.3e}" if lo == hi
                  else f"clamp [{lo:.3e}, {hi:.3e}]")
        print(f"\n  {eq.upper()}   unit {UNITS[eq]}   {window}   weight {W[eq]}")
        print(f"{'V':>9}{'RAW residual':>15}{'divisor':>14}{'AFTER':>11}"
              f"{'loss':>11}{'w*loss':>11}{'at floor':>10}{'at cap':>9}")
        for c in cases:
            star = "*" if any(abs(c.V - e) < 1e-6 for e in EXCLUDE) else " "
            fl, cp = c.clamp_frac(eq)
            L = c.loss(eq)
            print(f"{c.V:>8.4f}{star}{sci(rms(c.res[eq]), 14)}"
                  f"{sci(rms(np.clip(c.dom[eq], lo, hi)), 14)}"
                  f"{num(rms(c.normalised(eq)), 11, 5)}{sci(L, 11)}"
                  f"{sci(W[eq]*L, 11)}{100*fl:>9.1f}%{100*cp:>8.1f}%")
    print()
    print("  'at floor' / 'at cap' = % of points where the clamp replaced the real")
    print("  dominant term.")
    print("    'at cap' > 0      ALWAYS a problem. That equation's *_REF is too")
    print("                      SMALL and its residual reads too LARGE.")
    print("    'at floor' high   NOT automatically a problem. iv, Qh and Qmass are")
    print("                      concentrated in a thin reaction zone near the")
    print("                      electrolyte and are ~0 over most of the electrode,")
    print("                      so the floor SHOULD take over there -- otherwise a")
    print("                      tiny residual divided by a tiny source amplifies")
    print("                      noise where no physics is happening.")
    print("    What IS a problem is 'at floor' varying NON-MONOTONICALLY with")
    print("    voltage: the equation then carries a different effective weight at")
    print("    each voltage, which destabilises multi-voltage training. Lower that")
    print("    equation's floor factor until the column is flat.")
    print()


def s3_summary(cases):
    print("=" * 100)
    print("3.  LOSS FLOOR SUMMARY -- compare these to your live loss plot")
    print("=" * 100)
    use = [c for c in cases if not any(abs(c.V - e) < 1e-6 for e in EXCLUDE)]
    if not use:
        use = cases
    print(f"  over the {len(use)} TRAINING voltages "
          f"({', '.join(f'{c.V:g}' for c in use)})\n")
    print(f"{'equation':<10}{'AFTER min':>12}{'AFTER max':>12}"
          f"{'loss min':>12}{'loss max':>12}{'weight':>9}{'w*loss max':>13}")
    for eq in EQS:
        r = [rms(c.normalised(eq)) for c in use]
        L = [c.loss(eq) for c in use]
        r = [q for q in r if np.isfinite(q)]
        L = [q for q in L if np.isfinite(q)]
        if not r:
            continue
        print(f"{eq:<10}{num(min(r),12,5)}{num(max(r),12,5)}"
              f"{sci(min(L),12)}{sci(max(L),12)}{W[eq]:>9.2f}"
              f"{sci(W[eq]*max(L),13)}")
    print()
    print("  DeepXDE reports loss AFTER multiplying by the weight, so the console")
    print("  numbers are the 'w*loss' column. LiveLossPlot divides it back out.")
    print("  Driving any PDE loss BELOW its floor means fitting COMSOL's own")
    print("  discretisation error, not the physics.")
    print()


def s4_parity(cases):
    print("=" * 100)
    print("4.  PARITY vs COMSOL'S OWN RESIDUALS")
    print("=" * 100)
    pairs = [("mom-x", "res_u"), ("mom-y", "res_v"), ("cont", "res_p"),
             ("energy", "res_T"), ("species", "res_w3")]
    avail = [(e, k) for e, k in pairs if k in cases[0].c]
    if not avail:
        print("  SKIPPED -- no res_* columns exported.\n")
        return
    print(f"{'V':>9}" + "".join(f"{e:>22}" for e, _ in avail))
    print(" " * 9 + "".join(f"{'corr / RMS ratio':>22}" for _ in avail))
    for c in cases:
        row = f"{c.V:>9.4f}"
        for eq, key in avail:
            mine, ref = c.res[eq], c.c[key]
            rr = rms(ref) / max(rms(mine), 1e-300)
            row += f"{cor(mine, ref):>+11.4f}{rr:>11.4f}"
        print(row)
    print()
    print("  corr ~ +1 means the equation FORM is right. An RMS ratio far from 1")
    print("  with corr ~ 1 is a finite-difference accuracy gap, not a wrong")
    print("  equation -- COMSOL differentiates its quadratic basis exactly, this")
    print("  script uses 3-point stencils. See section 5.")
    print("  SPECIES is the exception: tcs.Res_w3 is the SIMPLIFIED -rho*D3*lap(w3)")
    print("  expression, which leaves out the grad(Mn) and mass-conservation")
    print("  correction terms COMSOL actually solves with. Low corr there is expected;")
    print("  judge species by its section-2 AFTER column instead.")
    print()


def s5_stencil(cases):
    print("=" * 100)
    print("5.  STENCIL SENSITIVITY OF THE BRINKMAN VISCOUS TERM")
    print("=" * 100)
    print("  The viscous term needs d2u/dy2 across a Brinkman screening layer of")
    print(f"  sqrt(kappa/eps_p) = {np.sqrt(PERM/EPS_G)*1e6:.2f} um. If the mesh barely")
    print("  resolves that, the finite-difference value is uncertain and so is any")
    print("  residual built on it. Two stencils are compared:")
    print("      tight = 3-point [1,-2,1]/h^2        wide = np.gradient applied twice")
    print()
    c0 = cases[0]
    dy = float(np.median(np.diff(c0.ys)))
    print(f"  mesh dy = {dy*1e6:.3f} um  ->  {np.sqrt(PERM/EPS_G)/dy:.1f} cells "
          f"per screening length")
    print()
    print(f"{'V':>9}{'visc_x tight':>15}{'visc_x wide':>14}{'ratio':>9}"
          f"{'corr':>9}{'visc/darcy x':>14}{'visc/darcy y':>14}")
    for c in cases:
        t, w_ = rms(c.visc_x), rms(c.visc_wide_x)
        print(f"{c.V:>9.4f}{sci(t, 15)}{sci(w_, 14)}{num(t/w_ if w_ else np.nan, 9, 3)}"
              f"{num(cor(c.visc_x, c.visc_wide_x), 9, 4)}"
              f"{num(t/max(rms(c.darcy_x),1e-300), 14, 3)}"
              f"{num(rms(c.visc_y)/max(rms(c.darcy_y),1e-300), 14, 4)}")
    print()
    print("  ratio far from 1.0 = the term is UNDER-RESOLVED and momentum-x's")
    print("  absolute residual should not be trusted to better than that factor.")
    print("  Refine the mesh in y if you need it tighter.")
    print()


def s6_settings(cases):
    print("=" * 100)
    print("6.  SETTINGS TO PASTE INTO script_pinn_v4.py")
    print("=" * 100)
    use = [c for c in cases if not any(abs(c.V - e) < 1e-6 for e in EXCLUDE)] or cases
    print("  Reference values that would put the clamp midpoint on the measured")
    print("  dominant term (geometric mean over the training voltages):")
    want = {"cont": "CONT_REF", "mom-x": "MOM_X_REF", "mom-y": "MOM_Y_REF",
            "ionic": "CHG_REF", "species": "SPEC_REF"}
    cur = {"CONT_REF": CONT_REF, "MOM_X_REF": MOM_X_REF, "MOM_Y_REF": MOM_Y_REF,
           "CHG_REF": CHG_REF, "SPEC_REF": SPEC_REF}
    print(f"\n{'name':<12}{'current':>14}{'suggested':>14}{'lo/hi span':>24}")
    for eq, nm in want.items():
        vals = [rms(c.dom[eq]) for c in use]
        vals = [v for v in vals if np.isfinite(v) and v > 0]
        if not vals:
            continue
        gm = float(np.exp(np.mean(np.log(vals))))
        print(f"{nm:<12}{sci(cur[nm],14)}{sci(gm,14)}"
              f"   {min(vals):.3e} .. {max(vals):.3e}")
    print()
    print("  Change a REF only if its 'at cap' or 'at floor' column in section 2")
    print("  is non-zero. A REF that clamps nothing is already fine -- the point")
    print("  of the clamp is to catch a wild network early in training, not to")
    print("  match the converged data exactly.")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 -- WHERE IN y DOES THE RESIDUAL LIVE?
#
#  Plotting fp.res_u in COMSOL shows it is huge at the channel-electrode
#  boundary, smaller at the electrode-membrane boundary and least in the middle.
#  That is the signature of the two Brinkman screening layers, NOT of equation
#  error: a strong-form residual reconstructed from a quadratic FEM basis is
#  O(h) wherever the solution varies on the mesh scale, and delta =
#  sqrt(kappa/eps_p) = 3.48 um against a mesh of ~1.5 um.
#
#  Why it matters: a single domain-RMS floor is meaningless if 85% of it comes
#  from 2% of the area. This section splits the electrode into bands measured in
#  screening lengths from each wall and reports, per band,
#      - the normalised residual in that band
#      - what FRACTION of the whole domain's sum-of-squares it contributes
#  The second number is the one to read. A band contributing far more than its
#  area share is where the loss actually lives.
# ══════════════════════════════════════════════════════════════════════════════
DELTA = float(np.sqrt(PERM / EPS_G))          # Brinkman screening length, 3.48 um
BAND_TRIM = 1                                 # smaller than TRIM: we WANT the edges


def _bands(c):
    """(label, boolean mask) per y-band, measured in screening lengths."""
    y = c.ys[:, None] * np.ones((1, c.nx))
    d_ch = y - c.ys.min()
    d_me = c.ys.max() - y
    t = BAND_TRIM
    cut = lambda a: a[t:-t, t:-t]
    d_ch, d_me = cut(d_ch), cut(d_me)
    # Bands are 2d / 5d / 15d rather than 1d / 3d / 10d so that the innermost
    # one still holds several mesh rows after the edge trim. At dy = 1.55 um and
    # d = 3.48 um, "0-2d" is ~4 rows; at 1d it would be one row or none.
    return [
        ("chan  0-2d",   (d_ch < 2 * DELTA)),
        ("chan  2-5d",   (d_ch >= 2 * DELTA) & (d_ch < 5 * DELTA)),
        ("chan  5-15d",  (d_ch >= 5 * DELTA) & (d_ch < 15 * DELTA)),
        ("middle >15d",  (d_ch >= 15 * DELTA) & (d_me >= 15 * DELTA)),
        ("memb  5-15d",  (d_me >= 5 * DELTA) & (d_me < 15 * DELTA)),
        ("memb  2-5d",   (d_me >= 2 * DELTA) & (d_me < 5 * DELTA)),
        ("memb  0-2d",   (d_me < 2 * DELTA)),
    ]


def s7_where(cases):
    print("=" * 100)
    print("7.  WHERE THE RESIDUAL LIVES  (y-bands in Brinkman screening lengths)")
    print("=" * 100)
    c0 = cases[0]
    dy = float(np.median(np.diff(c0.ys)))
    Ly = float(c0.ys.max() - c0.ys.min())
    print(f"  screening length d = sqrt(kappa/eps_p) = {DELTA*1e6:.2f} um")
    print(f"  electrode thickness = {Ly*1e6:.1f} um = {Ly/DELTA:.0f} d")
    print(f"  mesh dy = {dy*1e6:.3f} um = {dy/DELTA:.2f} d   "
          f"({DELTA/dy:.1f} cells per screening length)")
    print(f"  y = 0 is the CHANNEL interface, y = {Ly*1e6:.1f} um is the MEMBRANE.")
    print(f"  edges trimmed by {BAND_TRIM} row only ({BAND_TRIM*dy*1e6:.2f} um), so the")
    print(f"  0-2d bands still include near-edge stencil rows -- upper bounds.")
    print()
    use = [c for c in cases if not any(abs(c.V - e) < 1e-6 for e in EXCLUDE)] or cases
    c = use[len(use) // 2]
    bands = _bands(c)
    t = BAND_TRIM
    print(f"  at V = {c.V:g}\n")
    print(f"{'band':<13}{'area %':>9}" +
          "".join(f"{e:>19}" for e in EQS))
    print(" " * 22 + "".join(f"{'resid / % of SS':>19}" for _ in EQS))
    tot_area = bands[0][1].size
    ss = {}
    for eq in EQS:
        n = c.normalised(eq)[t:-t, t:-t]
        ss[eq] = float(np.nansum(np.where(np.isfinite(n), n, 0.0) ** 2))
    for lab, m in bands:
        row = f"{lab:<13}{100*m.sum()/tot_area:>8.2f}%"
        for eq in EQS:
            n = c.normalised(eq)[t:-t, t:-t][m]
            n = n[np.isfinite(n)]
            if n.size == 0 or ss[eq] <= 0:
                row += " " * 19
                continue
            r = float(np.sqrt(np.mean(n ** 2)))
            frac = 100.0 * float(np.sum(n ** 2)) / ss[eq]
            row += f"{r:>11.5f}{frac:>7.1f}%"
        print(row)
    print()
    print("  READ THE % COLUMN. A band contributing much more than its area share")
    print("  is where that equation's loss actually is. The second table below is")
    print("  the sharper test: it ratios the near-wall bands against the middle.")
    print()
    print("  Channel-side vs membrane-side vs middle, all training voltages,")
    print("  momentum-x normalised residual:")
    print(f"{'V':>9}{'chan 0-5d':>12}{'middle':>12}{'memb 0-5d':>12}"
          f"{'chan/middle':>13}{'memb/middle':>13}")
    for cc in use:
        bb = dict(_bands(cc))
        n = cc.normalised("mom-x")[t:-t, t:-t]
        def band_rms(keys):
            m = np.zeros_like(bb["middle >15d"])
            for k in keys:
                m = m | bb[k]
            q = n[m]
            q = q[np.isfinite(q)]
            return float(np.sqrt(np.mean(q ** 2))) if q.size else np.nan
        ch = band_rms(["chan  0-2d", "chan  2-5d"])
        mi = band_rms(["middle >15d"])
        me = band_rms(["memb  0-2d", "memb  2-5d"])
        print(f"{cc.V:>9.4f}{ch:>12.5f}{mi:>12.5f}{me:>12.5f}"
              f"{ch/mi if mi else np.nan:>13.1f}{me/mi if mi else np.nan:>13.1f}")
    print()
    print("=" * 100)
    print("PASTE EVERYTHING ABOVE BACK.")
    print("=" * 100)


def main():
    files = sorted(glob.glob(FILEGLOB),
                   key=lambda f: float(re.search(r"_([\d.]+)\.txt$", f).group(1)))
    if not files:
        sys.exit(f"no files matching {FILEGLOB} in {os.getcwd()}")
    cases = []
    for p in files:
        try:
            cases.append(Case(p))
        except Exception as e:
            print(f"  [skip] {os.path.basename(p)}: {type(e).__name__}: {e}")
    if not cases:
        sys.exit("no file could be parsed")
    for fn in (s0_inventory, s1_terms, s2_before_after, s3_summary,
               s4_parity, s5_stencil, s6_settings, s7_where):
        try:
            fn(cases)
        except Exception as e:
            import traceback
            print(f"  !! {fn.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
            print()


if __name__ == "__main__":
    main()