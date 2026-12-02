"""
audit_export3.py  --  test the cathode-electrode PDEs against the COMSOL export,
using the EXACT residual expressions taken from the COMSOL model report.

Run in the folder holding the export files:

    python audit_export3.py

WHAT CHANGED vs audit_export2.py
--------------------------------
audit_export2 tested MY guesses at the equations. This one tests the equations
the report literally states COMSOL evaluates on Domain 3:

  fp.res_u = px + rho*u*ux/eps^2 + rho*v*uy/eps^2
             - (-mu*kinv_xx - DFstab)*u + mu*kinv_xy*v
             - (d(2*ux,x) + d(uy+vx,y))*mu/eps
             - Fx
             + (Qm/eps^2 + rho*u*d(1/eps,x)/eps + rho*v*d(1/eps,y)/eps)*u

  fp.res_p = rho*(ux + vy) - Qm                    <- NON-conservative

  tcs.Res_w3 = -rho*Df_w3xx*w3xx - rho*Df_w3xy*w3xy
               -rho*Df_w3yx*w3yx - rho*Df_w3yy*w3yy
               +rho*u*w3x + rho*v*w3y
               -R_w3 + Qmass*w3                    <- NON-conservative, solves H2

  ht.res_T = -k_effxx*Txx - k_effxy*Txy - k_effyx*Tyx - k_effyy*Tyy
             -(qs + qs_oop)*T
             +C_eff*(thetaux*Tx + thetauy*Ty)
             -D_Hx*Tx - D_Hy*Ty                    <- enthalpy-diffusion flux
             -Q - Qoop

Columns are matched BY NAME from the header for everything past column 9, so
the script degrades gracefully: any test whose inputs were skipped by the
exporter is reported as SKIPPED rather than crashing.

Reference values from the report's parameter table, for cross-checking:
    sigma_l = 2.8973 S/m (bulk),  we2.flxx = eps_l^1.5,  -> sigmaleff = 0.70573
    sigma_c = 30175 S/m (used uncorrected)
    perm_c  = 4.228e-12 m^2       eps_g_c = 0.35   tor_c = 3   del_c = 1e-6
    eps_l_c = 0.39                avc = 1.08e5 1/m
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import glob
import re
import sys

import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS -- all from the report's parameter table
# ══════════════════════════════════════════════════════════════════════════════
M_H2O, M_H2 = 0.018015, 0.002016          # kg/mol   (w1 = H2O, w3 = H2)
R_u, F = 8.314462618, 96485.33212

EPS_G   = 0.35            # eps_g_c   -- fp.epsilon_p, tcs porosity
TOR     = 3.0             # tor_c
DEL_C   = 1.0e-6          # del_c
PERM    = 4.228e-12       # perm_c
EPS_L   = 0.39            # eps_l_c
SIGMA_L_BULK = 2.8973     # parameter sigma_l
SIGMA_S      = 30175.0    # parameter sigma_c, used with NO correction
AVC          = 1.080e5    # avc
D_BIN   = 9.18e-4         # the constant inside tcs.Df_w3xx

SIGMA_L_EFF = SIGMA_L_BULK * EPS_L ** 1.5     # = we2.sigmaleffxx

TRIM = 4                  # rows/cols dropped at each edge before any statistic
FILEGLOB = "2D_electrode_*.txt"

np.seterr(all="ignore")


# ══════════════════════════════════════════════════════════════════════════════
#  IO
# ══════════════════════════════════════════════════════════════════════════════
def read_file(path):
    """Return (names, data). names[i] is the column label for data[:, i]."""
    with open(path, "r") as fh:
        first = fh.readline().strip().lstrip("#").strip()
    names = [t.strip() for t in re.split(r"\t|\s{2,}", first) if t.strip()]

    data = None
    for skip in range(0, 6):
        try:
            cand = np.loadtxt(path, skiprows=skip)
        except Exception:
            continue
        if cand.ndim == 2 and cand.shape[0] > 100:
            data = cand
            break
    if data is None:
        raise RuntimeError(f"could not parse {path}")

    if len(names) != data.shape[1]:
        # header did not split cleanly -- fall back to positional-only
        names = [f"col{i}" for i in range(data.shape[1])]
    return names, data


def to_grid(data):
    """Reshape scattered structured output onto (ny, nx, ncol), filling holes."""
    xr = np.round(data[:, 0], 12)
    yr = np.round(data[:, 1], 12)
    xs, ys = np.unique(xr), np.unique(yr)
    G = np.full((len(ys), len(xs), data.shape[1]), np.nan)
    G[np.searchsorted(ys, yr), np.searchsorted(xs, xr), :] = data

    frac = np.isnan(G[:, :, 0]).mean()
    for k in range(data.shape[1]):
        A = G[:, :, k]
        for j in range(len(ys)):
            m = np.isnan(A[j])
            if m.any() and not m.all():
                A[j][m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), A[j][~m])
        for i in range(len(xs)):
            m = np.isnan(A[:, i])
            if m.any() and not m.all():
                A[:, i][m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), A[:, i][~m])
        G[:, :, k] = A
    return xs, ys, G, frac


# ══════════════════════════════════════════════════════════════════════════════
#  DERIVATIVES AND STATISTICS
# ══════════════════════════════════════════════════════════════════════════════
class Grid:
    def __init__(self, xs, ys):
        self.xs, self.ys = xs, ys

    def dx(self, f):
        return np.gradient(f, self.xs, axis=1)

    def dy(self, f):
        return np.gradient(f, self.ys, axis=0)

    def dxx(self, f):
        return self.dx(self.dx(f))

    def dyy(self, f):
        return self.dy(self.dy(f))

    def dxy(self, f):
        return self.dy(self.dx(f))


def core(a):
    return a[TRIM:-TRIM, TRIM:-TRIM]


def rms(a):
    c = core(np.asarray(a, dtype=float)).ravel()
    c = c[np.isfinite(c)]
    return float(np.sqrt(np.mean(c ** 2))) if c.size else float("nan")


def cor(a, b):
    a = core(np.asarray(a, dtype=float)).ravel()
    b = core(np.asarray(b, dtype=float)).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def fit_scale(term, target):
    """Least-squares c minimising ||target - c*term||."""
    a = core(np.asarray(term, dtype=float)).ravel()
    b = core(np.asarray(target, dtype=float)).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or not np.any(a[m]):
        return float("nan")
    return float(a[m] @ b[m] / (a[m] @ a[m]))


def rel(res, terms):
    """residual RMS divided by the RMS of the largest contributing term."""
    den = max([rms(t) for t in terms] + [0.0])
    return rms(res) / den if den > 0 else float("nan")


def fmt(v, w=10, p=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return " " * (w - 3) + "n/a"
    if v != 0 and (abs(v) >= 10 ** (w - p - 2) or abs(v) < 10 ** -(p + 1)):
        return f"{v:>{w}.2e}"      # keep the column width when it would overflow
    return f"{v:>{w}.{p}f}"


def sci(v, w=12):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return " " * (w - 3) + "n/a"
    return f"{v:>{w}.4e}"


# ══════════════════════════════════════════════════════════════════════════════
#  PER-FILE FIELD BUNDLE
# ══════════════════════════════════════════════════════════════════════════════
class Case:
    """Holds the grid, the named columns, and the derived fields for one voltage."""

    BASE = ["x", "y", "u", "v", "p", "w1", "T", "phil", "phis"]

    def __init__(self, path):
        self.path = path
        m = re.search(r"_([\d.]+)\.txt$", os.path.basename(path))
        self.V = float(m.group(1)) if m else float("nan")

        names, data = read_file(path)
        self.xs, self.ys, G, self.holes = to_grid(data)
        self.g = Grid(self.xs, self.ys)
        self.ny, self.nx = G.shape[0], G.shape[1]

        # first nine columns are positional by contract
        self.f = {}
        for i, key in enumerate(self.BASE):
            if i < G.shape[2]:
                self.f[key] = G[:, :, i]
        # everything past nine is by name
        self.have = {}
        for i in range(len(self.BASE), G.shape[2]):
            nm = names[i] if i < len(names) else f"col{i}"
            self.have[nm] = G[:, :, i]

        self._derive()

    # -- helpers ---------------------------------------------------------------
    def col(self, name, default=None):
        """Named extra column, or default (scalar or array) if it was skipped."""
        if name in self.have:
            return self.have[name]
        if default is None:
            return None
        return np.full_like(self.f["T"], float(default)) if np.isscalar(default) else default

    def has(self, *names):
        return all(n in self.have for n in names)

    # -- derived fields --------------------------------------------------------
    def _derive(self):
        g = self.g
        u, v, p, T = self.f["u"], self.f["v"], self.f["p"], self.f["T"]
        w1 = self.f["w1"]

        # w3 = H2 mass fraction: exported if available, else from mass constraint
        w3 = self.col("w3")
        self.w3_from_constraint = w3 is None
        if w3 is None:
            w3 = 1.0 - w1
        self.w3 = w3

        # mixture molar mass and density
        self.Mn = 1.0 / (w1 / M_H2O + w3 / M_H2)
        self.rho = p * self.Mn / (R_u * T)

        # mole fractions
        nH2O = w1 / M_H2O
        nH2 = w3 / M_H2
        self.xH2O = nH2O / (nH2O + nH2)
        self.xH2 = 1.0 - self.xH2O

        # first and second derivatives of everything the residuals need
        self.d = {}
        for key, fld in (("u", u), ("v", v), ("p", p), ("T", T),
                         ("w1", w1), ("w3", w3),
                         ("phil", self.f["phil"]), ("phis", self.f["phis"])):
            self.d[key] = dict(
                x=g.dx(fld), y=g.dy(fld),
                xx=g.dxx(fld), yy=g.dyy(fld), xy=g.dxy(fld),
            )

        # iv: exported local current source
        self.iv = self.col("we2.iv_h2gder1")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 0 -- inventory
# ══════════════════════════════════════════════════════════════════════════════
WANTED = [
    ("fp.res_u", "T1 x-momentum residual"),
    ("fp.res_v", "T1 y-momentum residual"),
    ("fp.res_p", "T1 continuity residual"),
    ("ht.res_T", "T1 energy residual"),
    ("tcs.Res_w3", "T1 species residual"),
    ("fp.Fx", "T2 volume force x"),
    ("fp.Fy", "T2 volume force y"),
    ("fp.DFstab", "T2 Darcy stabilisation"),
    ("we2.uWx", "T2 correction velocity x"),
    ("we2.uWy", "T2 correction velocity y"),
    ("fp.Qm", "T2 mass source into flow"),
    ("fp.mu", "T2 viscosity"),
    ("w3", "T3 solved mass fraction (H2)"),
    ("tcs.Df_w3xx", "T3 diffusivity xx"),
    ("tcs.Df_w3yy", "T3 diffusivity yy"),
    ("tcs.Qmass", "T3 net mass source"),
    ("tcs.R_w3", "T3 reaction rate"),
    ("tcs.Dav_w1", "T3 old diffusivity"),
    ("ht.porous.fluid.thetaux", "T4 convection velocity x"),
    ("ht.porous.fluid.thetauy", "T4 convection velocity y"),
    ("ht.porous.fluid.D_Hx", "T4 enthalpy-diffusion x"),
    ("ht.porous.fluid.D_Hy", "T4 enthalpy-diffusion y"),
    ("ht.porous.fluid.C_eff", "T4 rho_f*cp_f"),
    ("ht.k_eqxx", "T4 conductivity xx"),
    ("ht.k_eqyy", "T4 conductivity yy"),
    ("ht.Q", "T4 heat source"),
    ("we2.sigmaleffxx", "T5 effective sigma_l"),
    ("we2.iv_h2gder1", "T5 local current source"),
    ("we2.Qh", "T5 total heat source"),
]


def section_inventory(cases):
    print("=" * 96)
    print("0.  FILE AND COLUMN INVENTORY")
    print("=" * 96)
    c0 = cases[0]
    print(f"  files            : {len(cases)}   V = "
          f"{', '.join(f'{c.V:g}' for c in cases)}")
    print(f"  grid             : {c0.nx} x {c0.ny}   "
          f"(holes filled: {100 * c0.holes:.2f}%)")
    print(f"  extra columns    : {len(c0.have)}")
    print()
    present, missing = [], []
    for nm, desc in WANTED:
        (present if nm in c0.have else missing).append((nm, desc))
    print("  PRESENT:")
    for nm, desc in present:
        print(f"      {nm:<28s} {desc}")
    if missing:
        print("  MISSING (tests needing these will report SKIPPED):")
        for nm, desc in missing:
            print(f"      {nm:<28s} {desc}")
    extra = [n for n in c0.have if n not in dict(WANTED)]
    if extra:
        print("  UNRECOGNISED columns (ignored): " + ", ".join(extra))
    if c0.w3_from_constraint:
        print("  NOTE: w3 was not exported -- using w3 = 1 - w1 (mass constraint).")
    print()
    _sanity(cases)


def _sanity(cases):
    """Catch a wrong column mapping before any residual is believed."""
    print("  SANITY CHECKS -- these must all pass or the column mapping is wrong:")
    c = cases[len(cases) // 2]
    checks = []

    def rng(a):
        a = core(np.asarray(a, float))
        a = a[np.isfinite(a)]
        return (float(a.min()), float(a.max())) if a.size else (np.nan, np.nan)

    lo, hi = rng(c.f["T"])
    checks.append(("T in 900-1400 K", 900 < lo and hi < 1400, f"{lo:.1f} .. {hi:.1f} K"))

    lo, hi = rng(c.f["p"])
    checks.append(("p near 1 atm", 5e4 < lo and hi < 5e5, f"{lo:.4e} .. {hi:.4e} Pa"))

    lo, hi = rng(c.f["w1"])
    checks.append(("w1 in (0,1)", 0 <= lo and hi <= 1, f"{lo:.4f} .. {hi:.4f}"))

    if not c.w3_from_constraint:
        s = c.f["w1"] + c.w3
        lo, hi = rng(s)
        checks.append(("w1 + w3 = 1", abs(lo - 1) < 2e-3 and abs(hi - 1) < 2e-3,
                       f"{lo:.6f} .. {hi:.6f}"))

    lo, hi = rng(c.rho)
    checks.append(("rho in 0.01-2 kg/m3", 0.005 < lo and hi < 5,
                   f"{lo:.4e} .. {hi:.4e} kg/m3"))

    sl = c.col("we2.sigmaleffxx")
    if sl is not None:
        v = rms(sl)
        checks.append((f"sigmaleff = {SIGMA_L_EFF:.5f}", abs(v / SIGMA_L_EFF - 1) < 0.02,
                       f"{v:.6f} S/m"))

    mu = c.col("fp.mu")
    if mu is not None:
        v = rms(mu)
        checks.append(("mu in 1e-5..1e-4 Pa.s", 5e-6 < v < 2e-4, f"{v:.4e} Pa.s"))

    if c.iv is not None:
        v = rms(c.iv)
        checks.append(("|iv| in 1e4..1e9 A/m3", 1e4 < v < 1e9, f"{v:.4e} A/m3"))

    dfx = c.col("tcs.Df_w3xx")
    if dfx is not None:
        v = rms(dfx)
        checks.append(("Df_w3xx in 1e-7..1e-3", 1e-7 < v < 1e-3, f"{v:.4e} m2/s"))

    nbad = 0
    for label, ok, detail in checks:
        nbad += 0 if ok else 1
        print(f"      [{'PASS' if ok else 'FAIL'}] {label:<26} {detail}")
    if nbad:
        print(f"\n      *** {nbad} CHECK(S) FAILED -- the first nine columns are read")
        print("      *** POSITIONALLY as x, y, u, v, p, w1, T, phil, phis. If your")
        print("      *** export used a different order, fix that before reading on.")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 -- COMSOL's own residuals, the numerical floor
# ══════════════════════════════════════════════════════════════════════════════
def section_comsol_residuals(cases):
    print("=" * 96)
    print("1.  COMSOL'S OWN EQUATION RESIDUALS  (absolute RMS, and / dominant term)")
    print("=" * 96)
    cols = [("fp.res_u", "mom-x", "N/m3"), ("fp.res_v", "mom-y", "N/m3"),
            ("fp.res_p", "cont", "kg/m3s"), ("ht.res_T", "energy", "W/m3"),
            ("tcs.Res_w3", "species", "kg/m3s")]
    avail = [c for c in cols if c[0] in cases[0].have]
    if not avail:
        print("  SKIPPED -- no res_* columns in the export.\n")
        return
    print("  Absolute RMS of COMSOL's residual:")
    hdr = f"{'V':>9}" + "".join(f"{lbl:>14}" for _, lbl, _ in avail)
    print(hdr)
    for c in cases:
        row = f"{c.V:>9.4f}"
        for nm, _, _ in avail:
            row += sci(rms(c.have[nm]), 14)
        print(row)
    print()
    print("  Relative to the biggest term in that equation (see sections below):")
    hdr = f"{'V':>9}" + "".join(f"{lbl:>14}" for _, lbl, _ in avail)
    print(hdr)
    for c in cases:
        scales = _dominant_scales(c)
        row = f"{c.V:>9.4f}"
        for nm, lbl, _ in avail:
            s = scales.get(lbl)
            row += fmt(rms(c.have[nm]) / s, 14, 5) if s else " " * 11 + "n/a"
        print(row)
    print()
    print("  READ THIS AS: the floor. A PINN residual below these numbers is")
    print("  fitting the discretisation error, not the physics.")
    print()


def _dominant_scales(c):
    """RMS of the LARGEST term of each equation, for normalising res_*."""
    def biggest(*terms):
        vals = [rms(t) for t in terms if t is not None]
        vals = [v for v in vals if np.isfinite(v)]
        return max(vals) if vals else None

    out = {}
    mu = c.col("fp.mu")
    if mu is not None:
        out["mom-x"] = biggest(mu * c.f["u"] / PERM, c.d["p"]["x"], c.col("fp.Fx"))
        out["mom-y"] = biggest(mu * c.f["v"] / PERM, c.d["p"]["y"], c.col("fp.Fy"))
    out["cont"] = biggest(c.rho * (c.d["u"]["x"] + c.d["v"]["y"]), c.col("fp.Qm"))

    dfx = c.col("tcs.Df_w3xx")
    conv3 = c.rho * (c.f["u"] * c.d["w3"]["x"] + c.f["v"] * c.d["w3"]["y"])
    out["species"] = biggest(
        c.rho * dfx * c.d["w3"]["xx"] if dfx is not None else None,
        conv3, c.col("tcs.R_w3"))

    Q = c.col("ht.Q") if c.col("ht.Q") is not None else c.col("we2.Qh")
    Ceff = c.col("ht.porous.fluid.C_eff")
    convT = (Ceff * (c.f["u"] * c.d["T"]["x"] + c.f["v"] * c.d["T"]["y"])
             if Ceff is not None else None)
    out["energy"] = biggest(Q, convT)
    return {k: v for k, v in out.items() if v and np.isfinite(v) and v > 0}


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 -- continuity
# ══════════════════════════════════════════════════════════════════════════════
def section_continuity(cases):
    print("=" * 96)
    print("2.  CONTINUITY   report form:  fp.res_p = rho*(ux + vy) - fp.Qm")
    print("=" * 96)
    print("  Comparing the report's NON-conservative form against the")
    print("  conservative div(rho u) that script_pinn_v3 currently uses.")
    print()
    print(f"{'V':>9}{'noncons':>11}{'conserv':>11}{'Qm/2Qmass':>12}"
          f"{'corr(mine,res_p)':>19}{'ratio':>12}")
    for c in cases:
        Qm = c.col("fp.Qm")
        if Qm is None and c.iv is not None:
            Qm = 2.0 * (-0.5 * c.iv * (M_H2 - M_H2O) / F)
        if Qm is None:
            print(f"{c.V:>9.4f}   need fp.Qm or we2.iv_h2gder1")
            continue

        divu = c.d["u"]["x"] + c.d["v"]["y"]
        noncons = c.rho * divu - Qm
        drx = c.g.dx(c.rho)
        dry = c.g.dy(c.rho)
        cons = c.rho * divu + c.f["u"] * drx + c.f["v"] * dry - Qm

        terms = [c.rho * divu, Qm]
        r_nc = rel(noncons, terms)
        r_c = rel(cons, terms)

        # does fp.Qm equal 2x the single-coupling value?
        if c.iv is not None:
            qsingle = -0.5 * c.iv * (M_H2 - M_H2O) / F
            ratio_q = fit_scale(qsingle, Qm)
        else:
            ratio_q = float("nan")

        rp = c.have.get("fp.res_p")
        cc = cor(noncons, rp) if rp is not None else float("nan")
        rr = fit_scale(noncons, rp) if rp is not None else float("nan")
        print(f"{c.V:>9.4f}{fmt(r_nc, 11)}{fmt(r_c, 11)}{fmt(ratio_q, 12, 4)}"
              f"{fmt(cc, 19)}{fmt(rr, 12, 3)}")
    print()
    print("  'noncons' should beat 'conserv' if the report is right.")
    print("  'Qm/2Qmass' near 1.00 confirms the duplicated Reacting Flow coupling.")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 -- momentum, exact report form
# ══════════════════════════════════════════════════════════════════════════════
def _momentum_terms(c):
    """Every term in fp.res_u / fp.res_v as the report writes them."""
    mu = c.col("fp.mu")
    if mu is None:
        return None
    u, v = c.f["u"], c.f["v"]
    du, dv = c.d["u"], c.d["v"]
    eps = EPS_G
    kinv = 1.0 / PERM
    Fx = c.col("fp.Fx", 0.0)
    Fy = c.col("fp.Fy", 0.0)
    Qm = c.col("fp.Qm", 0.0)
    stab = c.col("fp.DFstab", 0.0)

    tx = {
        "px": c.d["p"]["x"],
        "inertia": c.rho * (u * du["x"] + v * du["y"]) / eps ** 2,
        "darcy": mu * kinv * u,
        "stab": stab * u,
        "viscous": -(2.0 * du["xx"] + du["yy"] + dv["xy"]) * mu / eps,
        "-Fx": -Fx,
        "Qm*u": Qm * u / eps ** 2,
    }
    ty = {
        "py": c.d["p"]["y"],
        "inertia": c.rho * (u * dv["x"] + v * dv["y"]) / eps ** 2,
        "darcy": mu * kinv * v,
        "stab": stab * v,
        "viscous": -(dv["xx"] + du["xy"] + 2.0 * dv["yy"]) * mu / eps,
        "-Fy": -Fy,
        "Qm*v": Qm * v / eps ** 2,
    }
    return tx, ty


def section_momentum(cases):
    print("=" * 96)
    print("3.  MOMENTUM   report form (fp.res_u / fp.res_v), every term")
    print("=" * 96)
    show = cases[:: max(1, len(cases) // 3)]
    for c in show:
        t = _momentum_terms(c)
        if t is None:
            print(f"  V = {c.V}:  SKIPPED -- need fp.mu\n")
            continue
        tx, ty = t
        print(f"  V = {c.V:g}")
        print(f"      {'term':<12}{'RMS(x)':>14}{'RMS(y)':>14}")
        for k in ("px", "inertia", "darcy", "stab", "viscous", "Qm*u"):
            ky = {"px": "py", "Qm*u": "Qm*v"}.get(k, k)
            print(f"      {k:<12}{sci(rms(tx[k]), 14)}{sci(rms(ty[ky]), 14)}")
        print(f"      {'-F':<12}{sci(rms(tx['-Fx']), 14)}{sci(rms(ty['-Fy']), 14)}")

        rx = sum(tx.values())
        ry = sum(ty.values())
        bigx = [tx[k] for k in tx if k != "px"] + [tx["px"]]
        bigy = [ty[k] for k in ty if k != "py"] + [ty["py"]]
        print(f"      {'residual':<12}{sci(rms(rx), 14)}{sci(rms(ry), 14)}")
        print(f"      {'/max term':<12}{fmt(rel(rx, bigx), 14, 5)}"
              f"{fmt(rel(ry, bigy), 14, 5)}")

        for nm, mine, lbl in (("fp.res_u", rx, "x"), ("fp.res_v", ry, "y")):
            if nm in c.have:
                print(f"      vs {nm}: corr = {cor(mine, c.have[nm]):+.4f}   "
                      f"scale = {fit_scale(mine, c.have[nm]):.4f}   "
                      f"RMS(COMSOL)/RMS(mine) = "
                      f"{rms(c.have[nm]) / max(rms(mine), 1e-300):.4f}")
        print()

    # ablation: which term closes x-momentum
    print("  ABLATION -- residual/max-term for x-momentum, dropping one term:")
    keys = ["inertia", "stab", "viscous", "-Fx", "Qm*u"]
    print(f"{'V':>9}{'all':>10}" + "".join(f"{'no ' + k:>12}" for k in keys))
    for c in cases:
        t = _momentum_terms(c)
        if t is None:
            continue
        tx, _ = t
        big = list(tx.values())
        row = f"{c.V:>9.4f}{fmt(rel(sum(tx.values()), big), 10)}"
        for k in keys:
            sub = {kk: vv for kk, vv in tx.items() if kk != k}
            row += fmt(rel(sum(sub.values()), big), 12)
        print(row)
    print()
    print("  A column LOWER than 'all' means that term is hurting -- either it is")
    print("  not in the real equation or it was exported wrong.")
    print()

    # y-momentum sanity: recover mu/kappa and compare to the nominal
    print("  PERMEABILITY CHECK -- mu/kappa recovered from the y-balance:")
    print(f"{'V':>9}{'mu/kappa fit':>16}{'implied kappa':>16}{'nominal':>14}{'ratio':>9}")
    for c in cases:
        mu = c.col("fp.mu")
        if mu is None:
            continue
        Fy = c.col("fp.Fy", 0.0)
        target = -(c.d["p"]["y"] - Fy)
        muK = fit_scale(c.f["v"], target)
        kap = rms(mu) / muK if muK and np.isfinite(muK) and muK != 0 else float("nan")
        print(f"{c.V:>9.4f}{sci(muK, 16)}{sci(kap, 16)}{sci(PERM, 14)}"
              f"{fmt(kap / PERM, 9, 3)}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 -- species, the H2 equation
# ══════════════════════════════════════════════════════════════════════════════
def _df_from_formula(c):
    """tcs.Df_w3xx as the report defines it, to check against the column."""
    f_eff = EPS_G / TOR
    d_pore = 2.0 * EPS_G * DEL_C / (3.0 * (1.0 - EPS_G))
    DW = d_pore * np.sqrt(8.0 * R_u * c.f["T"] / (np.pi * M_H2)) / 3.0
    denom = c.xH2O / ((1.0 - c.xH2) * D_BIN) + 1.0 / DW
    return f_eff / denom


def section_species(cases):
    print("=" * 96)
    print("4.  SPECIES   report form: tcs.Res_w3, NON-conservative, solves w3 = H2")
    print("=" * 96)

    print("  4a. Is the exported diffusivity what the report's formula gives?")
    print(f"{'V':>9}{'Df_w3xx col':>15}{'formula':>15}{'ratio':>9}"
          f"{'Dav_w1 col':>14}{'Df_w3/Dav_w1':>15}")
    for c in cases:
        dfx = c.col("tcs.Df_w3xx")
        dav = c.col("tcs.Dav_w1")
        form = _df_from_formula(c)
        a = rms(dfx) if dfx is not None else float("nan")
        b = rms(form)
        d = rms(dav) if dav is not None else float("nan")
        print(f"{c.V:>9.4f}{sci(a, 15)}{sci(b, 15)}{fmt(a / b, 9, 3)}"
              f"{sci(d, 14)}{fmt(a / d if d else float('nan'), 15, 3)}")
    print("  'Df_w3/Dav_w1' is the factor the old audit was missing -- if it is")
    print("  near 1.6 that is where SPEC_GAIN came from.")
    print()

    print("  4b. Four candidate forms, residual / largest term")
    print(f"{'V':>9}{'report(w3)':>13}{'no Qmass*w':>13}{'conserv(w3)':>14}"
          f"{'old(w1,cons)':>15}{'G_fit':>12}")
    for c in cases:
        dfx = c.col("tcs.Df_w3xx")
        dfy = c.col("tcs.Df_w3yy", dfx)
        if dfx is None:
            dfx = dfy = _df_from_formula(c)
        Rw3 = c.col("tcs.R_w3")
        if Rw3 is None and c.iv is not None:
            Rw3 = -0.5 * M_H2 * c.iv / F
        Qmass = c.col("tcs.Qmass")
        if Qmass is None and c.iv is not None:
            Qmass = -0.5 * c.iv * (M_H2 - M_H2O) / F
        if Rw3 is None or Qmass is None:
            print(f"{c.V:>9.4f}   need tcs.R_w3 / tcs.Qmass or we2.iv_h2gder1")
            continue

        d3 = c.d["w3"]
        rho = c.rho
        diff = -rho * (dfx * d3["xx"] + dfy * d3["yy"])
        conv = rho * (c.f["u"] * d3["x"] + c.f["v"] * d3["y"])
        src = -Rw3
        mass = Qmass * c.w3

        terms = [diff, conv, src, mass]
        r_report = rel(diff + conv + src + mass, terms)
        r_noQ = rel(diff + conv + src, terms)

        # conservative version of the same equation
        jx = -rho * dfx * d3["x"]
        jy = -rho * dfy * d3["y"]
        divj = c.g.dx(jx) + c.g.dy(jy)
        r_cons = rel(conv + divj + src + mass, [divj, conv, src, mass])

        # the old form: w1, conservative, Dav_w1, R for H2O
        dav = c.col("tcs.Dav_w1")
        if dav is not None and c.iv is not None:
            d1 = c.d["w1"]
            Rw1 = -c.iv * M_H2O / (2.0 * F)
            jx1 = -rho * dav * d1["x"]
            jy1 = -rho * dav * d1["y"]
            divj1 = c.g.dx(jx1) + c.g.dy(jy1)
            conv1 = rho * (c.f["u"] * d1["x"] + c.f["v"] * d1["y"])
            r_old = rel(conv1 + divj1 - Rw1, [divj1, conv1, Rw1])
        else:
            r_old = float("nan")

        # scale that the diffusion term would need -- 1.0 means Df is right
        G = fit_scale(diff, -(conv + src + mass))
        print(f"{c.V:>9.4f}{fmt(r_report, 13)}{fmt(r_noQ, 13)}{fmt(r_cons, 14)}"
              f"{fmt(r_old, 15)}{fmt(G, 12, 3)}")
    print()

    print("  4c. Against COMSOL's own tcs.Res_w3")
    if "tcs.Res_w3" not in cases[0].have:
        print("      SKIPPED -- tcs.Res_w3 not exported.")
    else:
        print(f"{'V':>9}{'RMS(mine)':>14}{'RMS(COMSOL)':>14}{'corr':>10}{'scale':>9}")
        for c in cases:
            dfx = c.col("tcs.Df_w3xx")
            dfy = c.col("tcs.Df_w3yy", dfx)
            Rw3 = c.col("tcs.R_w3")
            Qmass = c.col("tcs.Qmass")
            if dfx is None or Rw3 is None or Qmass is None:
                continue
            d3 = c.d["w3"]
            mine = (-c.rho * (dfx * d3["xx"] + dfy * d3["yy"])
                    + c.rho * (c.f["u"] * d3["x"] + c.f["v"] * d3["y"])
                    - Rw3 + Qmass * c.w3)
            ref = c.have["tcs.Res_w3"]
            print(f"{c.V:>9.4f}{sci(rms(mine), 14)}{sci(rms(ref), 14)}"
                  f"{fmt(cor(mine, ref), 10)}{fmt(fit_scale(mine, ref), 9, 3)}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 -- energy
# ══════════════════════════════════════════════════════════════════════════════
def section_energy(cases):
    print("=" * 96)
    print("5.  ENERGY   report form: ht.res_T, NON-conservative, with D_H*grad(T)")
    print("=" * 96)

    print("  5a. Is ht.porous.fluid.thetau the velocity u, or eps*u?")
    if not cases[0].has("ht.porous.fluid.thetauy"):
        print("      SKIPPED -- thetau not exported. This factor of 0.35 stays open.")
    else:
        print(f"{'V':>9}{'thetauy/v':>12}{'thetaux/u':>12}{'verdict':>22}")
        for c in cases:
            ry = fit_scale(c.f["v"], c.have["ht.porous.fluid.thetauy"])
            rx = (fit_scale(c.f["u"], c.have["ht.porous.fluid.thetaux"])
                  if c.has("ht.porous.fluid.thetaux") else float("nan"))
            if np.isfinite(ry):
                verdict = ("thetau = u" if abs(ry - 1) < 0.05 else
                           f"thetau = {ry:.3f}*u" if abs(ry - EPS_G) > 0.02
                           else "thetau = eps*u")
            else:
                verdict = "?"
            print(f"{c.V:>9.4f}{fmt(ry, 12, 4)}{fmt(rx, 12, 4)}{verdict:>22}")
    print()

    print("  5b. Term magnitudes and residual")
    for c in cases[:: max(1, len(cases) // 3)]:
        keq_x = c.col("ht.k_eqxx")
        keq_y = c.col("ht.k_eqyy", keq_x)
        Ceff = c.col("ht.porous.fluid.C_eff")
        thx = c.col("ht.porous.fluid.thetaux")
        thy = c.col("ht.porous.fluid.thetauy")
        DHx = c.col("ht.porous.fluid.D_Hx", 0.0)
        DHy = c.col("ht.porous.fluid.D_Hy", 0.0)
        Q = c.col("ht.Q")
        if Q is None:
            Q = c.col("we2.Qh")
        if keq_x is None or Ceff is None or Q is None:
            print(f"  V = {c.V}:  SKIPPED -- need ht.k_eqxx, "
                  f"ht.porous.fluid.C_eff and ht.Q (or we2.Qh)\n")
            continue
        if thx is None:
            thx, thy = c.f["u"], c.f["v"]

        dT = c.d["T"]
        cond = -(keq_x * dT["xx"] + keq_y * dT["yy"])
        conv = Ceff * (thx * dT["x"] + thy * dT["y"])
        enth = -(DHx * dT["x"] + DHy * dT["y"])
        src = -Q

        print(f"  V = {c.V:g}")
        for lbl, t in (("conduction", cond), ("convection", conv),
                       ("enthalpy D_H", enth), ("source -Q", src)):
            print(f"      {lbl:<14}{sci(rms(t), 14)}")
        full = cond + conv + enth + src
        noDH = cond + conv + src
        terms = [cond, conv, src]
        print(f"      {'residual':<14}{sci(rms(full), 14)}"
              f"   /max = {rel(full, terms):.5f}")
        print(f"      {'without D_H':<14}{sci(rms(noDH), 14)}"
              f"   /max = {rel(noDH, terms):.5f}")
        if "ht.res_T" in c.have:
            ref = c.have["ht.res_T"]
            print(f"      vs ht.res_T: corr = {cor(full, ref):+.4f}   "
                  f"scale = {fit_scale(full, ref):.4f}   "
                  f"RMS(COMSOL) = {rms(ref):.4e}")
        print()

    print("  5c. All voltages, residual / largest term")
    print(f"{'V':>9}{'report form':>14}{'no D_H':>10}{'conserv k':>12}"
          f"{'v3 (eps*u,no D_H)':>20}")
    for c in cases:
        keq_x = c.col("ht.k_eqxx")
        keq_y = c.col("ht.k_eqyy", keq_x)
        Ceff = c.col("ht.porous.fluid.C_eff")
        Q = c.col("ht.Q") if c.col("ht.Q") is not None else c.col("we2.Qh")
        if keq_x is None or Ceff is None or Q is None:
            continue
        thx = c.col("ht.porous.fluid.thetaux", c.f["u"])
        thy = c.col("ht.porous.fluid.thetauy", c.f["v"])
        DHx = c.col("ht.porous.fluid.D_Hx", 0.0)
        DHy = c.col("ht.porous.fluid.D_Hy", 0.0)
        dT = c.d["T"]
        cond = -(keq_x * dT["xx"] + keq_y * dT["yy"])
        conv = Ceff * (thx * dT["x"] + thy * dT["y"])
        enth = -(DHx * dT["x"] + DHy * dT["y"])
        src = -Q
        terms = [cond, conv, src]
        condc = -(c.g.dx(keq_x * dT["x"]) + c.g.dy(keq_y * dT["y"]))
        conv_v3 = Ceff * (c.f["u"] * dT["x"] + c.f["v"] * dT["y"])
        print(f"{c.V:>9.4f}{fmt(rel(cond + conv + enth + src, terms), 14)}"
              f"{fmt(rel(cond + conv + src, terms), 10)}"
              f"{fmt(rel(condc + conv + enth + src, terms), 12)}"
              f"{fmt(rel(condc + conv_v3 + src, terms), 20)}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 -- charge
# ══════════════════════════════════════════════════════════════════════════════
def section_charge(cases):
    print("=" * 96)
    print("6.  CHARGE   -sigma_l_eff*lap(phil) = iv   and   -sigma_s*lap(phis) = -iv")
    print("=" * 96)
    print(f"  expected sigma_l_eff = {SIGMA_L_BULK} * {EPS_L}^1.5 = "
          f"{SIGMA_L_EFF:.6f} S/m")
    print(f"  expected sigma_s     = {SIGMA_S:.0f} S/m (no correction)")
    print()
    print(f"{'V':>9}{'sigmaleff col':>16}{'ionic res':>12}{'elec res':>11}"
          f"{'sig_l fit':>12}{'sig_s fit':>12}")
    for c in cases:
        if c.iv is None:
            print(f"{c.V:>9.4f}   need we2.iv_h2gder1")
            continue
        sl_col = c.col("we2.sigmaleffxx")
        sl = rms(sl_col) if sl_col is not None else SIGMA_L_EFF
        lap_l = c.d["phil"]["xx"] + c.d["phil"]["yy"]
        lap_s = c.d["phis"]["xx"] + c.d["phis"]["yy"]
        ionic = -sl * lap_l - c.iv
        elec = -SIGMA_S * lap_s + c.iv
        sl_fit = fit_scale(-lap_l, c.iv)
        ss_fit = fit_scale(lap_s, c.iv)
        print(f"{c.V:>9.4f}{fmt(sl, 16, 5)}{fmt(rel(ionic, [sl * lap_l, c.iv]), 12)}"
              f"{fmt(rel(elec, [SIGMA_S * lap_s, c.iv]), 11)}"
              f"{fmt(sl_fit, 12, 5)}{sci(ss_fit, 12)}")
    print()
    print("  'sig_l fit' is sigma_l recovered from the data alone; compare to")
    print(f"  {SIGMA_L_EFF:.5f}. 'sig_s fit' should land near {SIGMA_S:.0f}.")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 -- what to change in script_pinn_v3.py
# ══════════════════════════════════════════════════════════════════════════════
def section_constants(cases):
    """Everything in this section is a number to paste into script_pinn_v3.py."""
    print("=" * 96)
    print("7.  CONSTANTS RECOVERED FROM THE DATA  (paste these into script_pinn_v3)")
    print("=" * 96)

    def med(vals):
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.median(vals)) if vals else float("nan")

    rows = []

    rows.append(("SIGMA_L_EFF", med([fit_scale(-(c.d["phil"]["xx"] + c.d["phil"]["yy"]),
                                               c.iv) for c in cases if c.iv is not None]),
                 f"expect {SIGMA_L_EFF:.5f}"))
    rows.append(("SIGMA_S", med([fit_scale(c.d["phis"]["xx"] + c.d["phis"]["yy"], c.iv)
                                 for c in cases if c.iv is not None]),
                 f"expect {SIGMA_S:.0f}"))
    rows.append(("QM_DOUBLE", med([
        fit_scale(-0.5 * c.iv * (M_H2 - M_H2O) / F, c.col("fp.Qm"))
        for c in cases if c.iv is not None and c.col("fp.Qm") is not None]),
        "1.0 = coupling fixed, 2.0 = still duplicated"))
    rows.append(("THETA_FACTOR", med([
        fit_scale(c.f["v"], c.col("ht.porous.fluid.thetauy"))
        for c in cases if c.col("ht.porous.fluid.thetauy") is not None]),
        f"1.0 -> use u;  {EPS_G} -> use eps_g*u in the energy convection"))
    rows.append(("DF_W3_over_DAV_W1", med([
        rms(c.col("tcs.Df_w3xx")) / rms(c.col("tcs.Dav_w1"))
        for c in cases
        if c.col("tcs.Df_w3xx") is not None and c.col("tcs.Dav_w1") is not None]),
        "if ~1.6 this replaces SPEC_GAIN exactly"))
    mu_med = med([rms(c.col("fp.mu")) for c in cases if c.col("fp.mu") is not None])
    rows.append(("MU", mu_med, "Pa.s, mixture"))
    note = (f"expect {mu_med / PERM:.4e}  (= MU / {PERM:.4e})"
            if np.isfinite(mu_med) else f"expect mu / {PERM:.4e}")
    rows.append(("MU_OVER_KAPPA", med([
        fit_scale(c.f["v"], -(c.d["p"]["y"] - c.col("fp.Fy", 0.0))) for c in cases]),
        note))

    print(f"  {'name':<20}{'from data':>16}   note")
    for nm, val, note in rows:
        print(f"  {nm:<20}{sci(val, 16)}   {note}")
    print()

    print("  RESIDUAL FLOORS -- set each PINN loss weight so the residual is not")
    print("  driven below the number in section 1 for that equation.")
    print()


def section_verdict(cases):
    print("=" * 96)
    print("8.  SUMMARY -- best form found for each equation")
    print("=" * 96)
    print("  Read sections 2-6 and pick the lowest column in each. The forms are:")
    print()
    print("  continuity  noncons : rho*(ux+vy) - Qm")
    print("              conserv : div(rho u) - Qm          <- v3 uses this")
    print("  species     report  : -rho*D*(w3xx+w3yy) + rho*u.grad(w3) - R_w3 + Qmass*w3")
    print("              old     : conservative, w1, Dav_w1 <- v3 uses this")
    print("  energy      report  : -k*(Txx+Tyy) + C_eff*thetau.grad(T)")
    print("                        - D_H.grad(T) - Q")
    print("              v3      : conservative k, u (not thetau), no D_H")
    print()
    print("  PASTE THE WHOLE OUTPUT BACK.")
    print("=" * 96)


# ══════════════════════════════════════════════════════════════════════════════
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
            print(f"  [skip] {p}: {e}")
    if not cases:
        sys.exit("no file could be parsed")

    section_inventory(cases)
    for fn in (section_comsol_residuals, section_continuity, section_momentum,
               section_species, section_energy, section_charge,
               section_constants):
        try:
            fn(cases)
        except Exception as e:
            import traceback
            print(f"  !! {fn.__name__} failed: {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
            print()
    section_verdict(cases)


if __name__ == "__main__":
    main()