
import matplotlib
matplotlib.use('Agg')         
import deepxde as dde
import numpy as np
import pandas as pd
import torch
import skopt 
from skopt import gp_minimize
from skopt.plots import plot_convergence, plot_objective
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP
from CoolProp.CoolProp import PropsSI
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, RobustScaler
import os


from properties import vectorized_binary_brokaw, vectorized_thermal_conductivity, effective_diff, binary_diff
from properties import _eval_enthalpy, _eval_entropy, cp_mixture_mass_torch, safe_range, mole_to_mass, torch_polyval 

dde.config.set_default_float('float32')
torch.set_default_dtype(torch.float32)

np.set_printoptions(precision=5, suppress=True)

os.makedirs('checkpoints_electrode_msffnn', exist_ok=True)

if torch.cuda.is_available():
    device = torch.device('cuda')
    print("=" * 30)
    print(f'Using GPU: {torch.cuda.get_device_name(0)}')
    print("=" * 30)
    torch.set_default_device("cuda")



# --- Check GPU memory ---
def check_gpu_memory():
    if not torch.cuda.is_available():
        print("No CUDA GPU available!")
        return
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        used = total - free
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Total:     {total / 1024**3:.2f} GB")
        print(f"  Used:      {used / 1024**3:.2f} GB")
        print(f"  Free:      {free / 1024**3:.2f} GB")
        print(f"  Allocated: {torch.cuda.memory_allocated(i) / 1024**3:.2f} GB")
        print(f"  Reserved:  {torch.cuda.memory_reserved(i) / 1024**3:.2f} GB")
    print()

print("=== BEFORE cleanup ===")
check_gpu_memory()


torch.cuda.empty_cache()         
torch.cuda.reset_peak_memory_stats()



import gc
gc.collect()                        
torch.cuda.empty_cache()         

print("=== AFTER cleanup ===")
check_gpu_memory()



I_CURRENT    = 0.00
M_H2O        = 0.018015
M_H2         = 0.002016
F_FARADAY    = 96485.0
S_H2O_PHYS   = -M_H2O * I_CURRENT / (2.0 * F_FARADAY)


SKIPROWS = 1                          # 2D_electrode_linear_*.txt has a single header line


DATA_DIR = "../channel_Data"         
CASES    = {"medlow" : 1.08, "med" : 1.14, "medhigh" : 1.283, "closetohigh" : 1.34,  "high": 1.4449}    
V_TEST   = [1.18, 1.38]                            
FIELD_TAG = {"u": "2Du", "v": "2Dv", "p": "2Dp", "Y": "2DY", "T": "2DT"}  
N_INTERIOR = 5000                          
 

def load_case(voltage):
    d = np.loadtxt(f"{DATA_DIR}/2D_electrode_linear_{voltage}.txt", skiprows=SKIPROWS)

    return d.astype(np.float32)

cases = {}
for tag, V in CASES.items():
    a = load_case(V)
    Vcol = np.full((len(a), 1), np.float32(V))
    cases[tag] = np.hstack([a, Vcol])       
electrode_param = np.vstack(list(cases.values()))
print(f"loaded {len(cases)} voltages, {electrode_param.shape[0]} total points, cols=[x,y,u,v,p,Y,T,V]")

## scale variables ##
def minmax_scale_min(col):
    lo, hi = float(col.min()), float(col.max())
    rng = hi - lo
    return np.float32(rng if rng > 1e-12 else 1.0), np.float32(lo)
 
# OVERRIDE the global scale constants so pde_channel uses the union-of-voltages scaling
x_SCALE_electrode,     x_min_electrode     = minmax_scale_min(electrode_param[:, 0])
y_SCALE_electrode,     y_min_electrode     = minmax_scale_min(electrode_param[:, 1])
u_SCALE_electrode,     u_min_electrode     = minmax_scale_min(electrode_param[:, 2])
v_SCALE_electrode,     v_min_electrode     = minmax_scale_min(electrode_param[:, 3])
p_SCALE_electrode,     p_min_electrode     = minmax_scale_min(electrode_param[:, 4])
Y_H2O_SCALE_electrode, Y_H2O_min_electrode = minmax_scale_min(electrode_param[:, 5])
T_SCALE_electrode,     T_min_electrode     = minmax_scale_min(electrode_param[:, 6])
phil_SCALE_electrode,  phil_min_electrode  = minmax_scale_min(electrode_param[:, 7])
phis_SCALE_electrode,  phis_min_electrode  = minmax_scale_min(electrode_param[:, 8])

# print all the scaling constants
print(f"x_SCALE_electrode = {x_SCALE_electrode:.6f}, x_min_electrode = {x_min_electrode:.6f}")
print(f"y_SCALE_electrode = {y_SCALE_electrode:.6f}, y_min_electrode = {y_min_electrode:.6f}")
print(f"u_SCALE_electrode = {u_SCALE_electrode:.6f}, u_min_electrode = {u_min_electrode:.6f}")
print(f"v_SCALE_electrode = {v_SCALE_electrode:.6f}, v_min_electrode =  {v_min_electrode:.6f}")
print(f"p_SCALE_electrode = {p_SCALE_electrode:.6f}, p_min_electrode =   {p_min_electrode:.6f}")
print(f"Y_H2O_SCALE_electrode = {Y_H2O_SCALE_electrode:.6f}, Y_H2O_min_electrode = {Y_H2O_min_electrode:.6f}")
print(f"T_SCALE_electrode = {T_SCALE_electrode:.6f}, T_min_electrode = {T_min_electrode:.6f}")
print(f"phil_SCALE_electrode = {phil_SCALE_electrode:.6f}, phil_min_electrode = {phil_min_electrode:.6f}")
print(f"phis_SCALE_electrode = {phis_SCALE_electrode:.6f}, phis_min_electrode = {phis_min_electrode:.6f}")


# voltage normalization
V_MIN, V_HI = min(CASES.values()), max(CASES.values())
V_SCALE = np.float32(V_HI - V_MIN)
ncV = lambda V: (np.asarray(V, np.float32) - V_MIN) / V_SCALE     # 0.96->0, 1.453->1
for vt in V_TEST:
    print(f"V range [{V_MIN}, {V_HI}] -> V_test {vt} maps to V_n = {float(ncV(vt)):.3f}")

PV_KNOTS = np.array(sorted(float(ncV(V)) for V in CASES.values()), dtype=np.float32)

def per_voltage_fit(col_idx):
    order = sorted(CASES.items(), key=lambda kv: float(ncV(kv[1])))
    s_vals, m_vals = [], []
    for tag, V in order:
        c = cases[tag][:, col_idx]
        lo, hi = float(c.min()), float(c.max())
        s_vals.append(max(hi - lo, 1e-30)); m_vals.append(lo)
    return np.array(s_vals, np.float32), np.array(m_vals, np.float32)

S_V,    M_V    = per_voltage_fit(3)
# S_T, M_T = per_voltage_fit(6)
S_PHIL, M_PHIL = per_voltage_fit(7)
S_PHIS, M_PHIS = per_voltage_fit(8)
PV = {"v": (S_V, M_V),  "phil": (S_PHIL, M_PHIL), "phis": (S_PHIS, M_PHIS)}
print(f"[per-voltage] V_n knots = {PV_KNOTS}")
print(f"  v    scale/voltage = {S_V}")
# print(f"  T    scale/voltage = {S_T}")
print(f"  phil scale/voltage = {S_PHIL}")
print(f"  phis scale/voltage = {S_PHIS}")

def pv_norm(x, vn, s_vals, m_vals):         
    s = np.interp(vn, PV_KNOTS, s_vals); m = np.interp(vn, PV_KNOTS, m_vals)
    return ((x - m) / s).astype(np.float32)
def pv_denorm(xn, vn, s_vals, m_vals):      
    s = np.interp(vn, PV_KNOTS, s_vals); m = np.interp(vn, PV_KNOTS, m_vals)
    return xn * s + m
def _interp_t(vn, xk, yk):                   
    vn = vn.detach().clamp(min=float(xk[0]), max=float(xk[-1]))
    out = torch.full_like(vn, float(yk[0]))
    for k in range(len(xk) - 1):
        x0, x1 = float(xk[k]), float(xk[k + 1]); y0, y1 = float(yk[k]), float(yk[k + 1])
        seg = y0 + (vn - x0) / (x1 - x0) * (y1 - y0)
        out = torch.where((vn >= x0) & (vn <= x1), seg, out)
    return out
def pv_scale_t(vn, s_vals): return _interp_t(vn, PV_KNOTS, s_vals)
def pv_min_t(vn, m_vals):   return _interp_t(vn, PV_KNOTS, m_vals)




Pref = 101330           
Tref = 750 + 273.15      
Y_H2O_ref = 0.89656     
phisref = 0.00       
rhoref = 0.11867    
cpref = 3603.6          
muref = 0.000034463      
kref = 0.25390          
Dref = 7.8e-4
phil_ref = 1.4539
phis_ref = 1.4539


def nc(val, vmin, vscale):                 
    return (val - vmin) / vscale
 

def to_norm_xyV(sub):                         
    return np.column_stack([
        nc(sub[:, 0], x_min_electrode, x_SCALE_electrode),
        nc(sub[:, 1], y_min_electrode, y_SCALE_electrode),
        ncV(sub[:, 9]),
    ]).astype(np.float32)
 

space_domain_electrode = dde.geometry.Cuboid([0, 0, 0], [1, 1, 1])
 

FIELD_COL = {"u": 2, "v": 3, "p": 4, "Y": 5, "T": 6, "phil": 7, "phis": 8}          
SCALE = {"u": (u_min_electrode, u_SCALE_electrode), "v": (v_min_electrode, v_SCALE_electrode),
         "p": (p_min_electrode, p_SCALE_electrode), "Y": (Y_H2O_min_electrode, Y_H2O_SCALE_electrode),
         "T": (T_min_electrode, T_SCALE_electrode), "phil": (phil_min_electrode, phil_SCALE_electrode),
         "phis": (phis_min_electrode, phis_SCALE_electrode)}
 
def edge_rows(arr, axis, side):               
    v = arr[:, axis]
    target = v.min() if side == "min" else v.max()
    return arr[np.isclose(v, target)]

def edge_rows_trimmed(arr, col, side, y_trim_frac=0.05):
    """Get edge rows but exclude corners (top/bottom y_trim_frac)."""
    vals = arr[:, col]
    target = vals.min() if side == "min" else vals.max()
    tol = (vals.max() - vals.min()) * 1e-4
    edge = arr[np.abs(vals - target) < tol]
    
    y_vals = edge[:, 1]
    y_lo = y_vals.min() + y_trim_frac * (y_vals.max() - y_vals.min())
    y_hi = y_vals.max() - y_trim_frac * (y_vals.max() - y_vals.min())
    return edge[(y_vals >= y_lo) & (y_vals <= y_hi)]

def boundary_bottom_electrode(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[1], 0.0)
 
def make_pointset_bc(rows_per_case, field, component):
    pts, vals = [], []
    for tag, arr in rows_per_case.items():
        pts.append(to_norm_xyV(arr))
        if field in PV:
            _svals, _mvals = PV[field]
            _val = pv_norm(arr[:, FIELD_COL[field]], ncV(arr[:, 9]), _svals, _mvals)
        else:
            vmin, vsc = SCALE[field]
            _val = nc(arr[:, FIELD_COL[field]], vmin, vsc)
        vals.append(_val[:, None].astype(np.float32))
    return dde.icbc.PointSetBC(np.vstack(pts).astype(np.float32), np.vstack(vals).astype(np.float32),
                               component=component)

inlet = {t: edge_rows_trimmed(a, 0, "min") for t, a in cases.items()}
outlet = {t: edge_rows_trimmed(a, 0, "max") for t, a in cases.items()}
interface  = {t: edge_rows_trimmed(a, 1, "min") for t, a in cases.items()}
membrane   = {t: edge_rows_trimmed(a, 1, "max") for t, a in cases.items()}
phis_ZERO_electrode = (0.0 - phis_min_electrode) / phis_SCALE_electrode  # = 0.0

bc_u_electrode_left    = make_pointset_bc(inlet, "u", 0)
bc_u_electrode_right  = make_pointset_bc(outlet, "u", 0)
bc_u_electrode_membrane = make_pointset_bc(membrane, "u", 0)
bc_v_electrode_left = make_pointset_bc(inlet, "v", 1)
bc_v_electrode_right = make_pointset_bc(outlet, "v", 1)
bc_v_electrode_membrane = make_pointset_bc(membrane, "v", 1)
bc_phil_electrode = make_pointset_bc(membrane, "phil", 5)
_phis0_pts  = [to_norm_xyV(_a) for _a in interface.values()]
_phis0_vals = [pv_norm(np.zeros(len(_a), np.float32), ncV(_a[:, 9]), S_PHIS, M_PHIS)[:, None] for _a in interface.values()]
bc_phis_interface = dde.icbc.PointSetBC(np.vstack(_phis0_pts).astype(np.float32),
                                        np.vstack(_phis0_vals).astype(np.float32), component=6)

physics_bcs_electrode = [bc_u_electrode_left, bc_u_electrode_right, bc_u_electrode_membrane, 
                       bc_v_electrode_left, bc_v_electrode_right, bc_v_electrode_membrane, 
                       bc_phil_electrode, bc_phis_interface]




p_max_electrode = electrode_param[:, 4].max()
_T_fit = np.linspace(float(725+273.15), float(975+273.15), 300)
_P_ref = float(p_max_electrode) 

_mu_H2O_ref = PropsSI('V', 'T', _T_fit, 'P', _P_ref, 'Water')
_mu_H2_ref  = PropsSI('V', 'T', _T_fit, 'P', _P_ref, 'Hydrogen')
_k_H2O_ref  = PropsSI('L', 'T', _T_fit, 'P', _P_ref, 'Water')
_k_H2_ref   = PropsSI('L', 'T', _T_fit, 'P', _P_ref, 'Hydrogen')

POLY_MU_H2O = np.polyfit(_T_fit, _mu_H2O_ref, 3)
POLY_MU_H2  = np.polyfit(_T_fit, _mu_H2_ref,  3)
POLY_K_H2O  = np.polyfit(_T_fit, _k_H2O_ref,  3)
POLY_K_H2   = np.polyfit(_T_fit, _k_H2_ref,   3)
print("=" * 30)
print(POLY_MU_H2O)
print(np.poly1d(POLY_MU_H2O))
print("=" * 30)

for _name, _poly, _ref in [
    ('mu_H2O', POLY_MU_H2O, _mu_H2O_ref),
    ('mu_H2',  POLY_MU_H2,  _mu_H2_ref),
    ('k_H2O',  POLY_K_H2O,  _k_H2O_ref),
    ('k_H2',   POLY_K_H2,   _k_H2_ref),
]:
    _err = np.max(np.abs((np.polyval(_poly, _T_fit) - _ref) / _ref)) * 100
    print("=" * 30)
    print(f"  {_name}: max relative error = {_err:.4f}%")
    print("=" * 30)

H2O_HIGH = torch.tensor([ 3.03399249E+00,  2.17691804E-03, -1.64072518E-07,
            -9.70419870E-11,  1.68200992E-14, -3.00042971E+04,  4.96677010E+00])

H2_HIGH  = torch.tensor([ 3.33727920E+00, -4.94024731E-05,  4.99456778E-07,
            -1.79566394E-10,  2.00255376E-14, -9.50158922E+02, -3.20502331E+00])
  
avc = 1.080e5


CONT_SCALE_ELECTRODE    = np.float32(3.343)       # v_y
MOMX_SCALE_ELECTRODE    = np.float32(9057)        # Knudsen slip (= 735 N/m^3; old equation without it: 4.394e4, Darcy)
MOMY_SCALE_ELECTRODE    = np.float32(1.749e6)     # pressure p_y (old equation: 1.743e6)
CHARGE_SCALE_ELECTRODE  = np.float32(0.1670)      # G*phi_yy     (= 9.146e7 A/m^3 / IV_REF)
SPECIES_SCALE_ELECTRODE = np.float32(1.226)       # reaction     (= 6.127 kg/(m^3 s); old Fick equation: 2.054)
ENERGY_SCALE_ELECTRODE  = np.float32(2.491)       # cond T_yy    (old, divided by the local rho cp: 2.59)

# some constants and reference values
x_REF = electrode_param[:, 0].max() - electrode_param[:, 0].min()  # [m]
y_REF = electrode_param[:, 1].max() - electrode_param[:, 1].min()  # [m]

u_REF = electrode_param[:, 2].max()
if abs(u_REF) < 1e-12:
    u_REF = 1.0  
v_REF = u_REF  

p_REF = rhoref * u_REF**2   

T_REF = float(750+273.15) 

Y_REF = float(0.8965)  

phis_REF = 1.4539 - 0.00
phil_REF = phil_SCALE_electrode
tau, por, perm = 3, 0.35, 4.228e-12

iexcat, avc = 5070.81935911665, 1.080e5         
calphaa, calphac = 0.7, 0.3                     
EEQ_RHE = -1.56144                                
ivref = 2 * avc * iexcat
R_u, F = 8.314462618, 96485.0                    
eps_l = 0.39                                     
sigma_l, sigma_s = 2.8973 * eps_l ** 1.5, 30175  
KINETICS_MOVE_PHI_ONLY = True
D_BULK = 9.18e-4                                 
del_c  = 1e-6                                   
D_PORE = 2 * por * del_c / (3 * (1 - por))     
M_H2O, M_H2 = 0.018015, 0.002016
Qmassref = ivref * (M_H2O - M_H2) / (2 * F) 
FG = por / tau                                    
M_H2O_TCS, M_H2_TCS = 0.018, 0.002              
M_H2O_WE2, M_H2_WE2 = 18.01528e-3, 2.01588e-3    


PHI_REF = R_u * T_REF / F                         
IV_REF  = avc * iexcat                           
_inv_Re_ref = muref / (rhoref * u_REF * y_REF)         
_inv_Da_ref = (y_REF ** 2) / perm                      



def knudsen_wall_velocity(w, pA, T, w_x, w_y, p_x, p_y):
    # all the we.{} come from COMSOL
    MA, MB = M_H2O_WE2, M_H2_WE2
    dn  = (1 - w) / MB + w / MA                                       # we2.denomMn = 1/Mn
    DWa = D_PORE * torch.sqrt(8 * R_u * T / (np.pi * MA)) / 3         # we2.DWH2O, Knudsen
    DWb = D_PORE * torch.sqrt(8 * R_u * T / (np.pi * MB)) / 3         # we2.DWH2
    Dab = (0.0101325 * T ** 1.75 * np.sqrt(1 / 2.01588 + 1 / 18.01528)
           / (pA * (6.12 ** (1 / 3) + 13.1 ** (1 / 3)) ** 2))        # we2.DH2H2O, Fuller
    dDW = ((1 - w) / (MB * DWb) + w / (MA * DWa)) / dn                # we2.denomDW
    den = (-w * (-1 / Dab - 1 / (DWa * dDW * DWb)) / (dn * MB) + (1 - w) / (Dab * MB * dn)
           + (1 - w / (dn * MA * DWa * dDW)) / DWa) * dDW
    c   = MA * (1 / (MA * DWa) - 1 / (MB * DWb)) / den
    dxa = 1 / (dn ** 2 * MA * MB)                                     # d(x_H2O)/d(w_H2O)
    kp  = w * (1 - 1 / (dDW * DWa)) / (pA * dn * MA)
    uWx = (dxa * w_x + kp * p_x) * c - p_x / (pA * dDW)               # we2.uDx - d(pA,x)/(pA*denomDW)
    uWy = (dxa * w_y + kp * p_y) * c - p_y / (pA * dDW)
    return uWx, uWy


def electrode_terms(x, y_pred, dn):

    u_n    = y_pred[:, 0:1]
    v_n    = y_pred[:, 1:2]
    p_n    = y_pred[:, 2:3]
    YH2O_n = y_pred[:, 3:4]
    T_n    = y_pred[:, 4:5]
    phil_n = y_pred[:, 5:6]
    phis_n = y_pred[:, 6:7]

    x_phys    = x[:, 0:1] * x_SCALE_electrode + x_min_electrode
    y_phys    = x[:, 1:2] * y_SCALE_electrode + y_min_electrode
    u_phys    = u_n * u_SCALE_electrode + u_min_electrode
    _Vn = x[:, 2:3].detach()
    _s_v = pv_scale_t(_Vn, S_V); _m_v = pv_min_t(_Vn, M_V)
    # _s_T = pv_scale_t(_Vn, S_T); _m_T = pv_min_t(_Vn, M_T)
    _s_phil = pv_scale_t(_Vn, S_PHIL); _m_phil = pv_min_t(_Vn, M_PHIL)
    _s_phis = pv_scale_t(_Vn, S_PHIS); _m_phis = pv_min_t(_Vn, M_PHIS)
    v_phys    = v_n * _s_v + _m_v
    p_phys    = p_n * p_SCALE_electrode + p_min_electrode
    YH2O_phys = YH2O_n * Y_H2O_SCALE_electrode + Y_H2O_min_electrode
    T_phys    = T_n * T_SCALE_electrode + T_min_electrode
    # T_phys    = T_n * _s_T + _m_T
    phil_phys = phil_n * _s_phil + _m_phil
    phis_phys = phis_n * _s_phis + _m_phis

    x_star = x_phys / x_REF
    y_star = y_phys / y_REF
    u_star   = u_phys / u_REF
    v_star  = v_phys / u_REF
    p_star = p_phys / (rhoref * (u_REF**2))
    YH2O_star = YH2O_phys / Y_REF
    T_star = T_phys / T_REF
    phis_star = phis_phys / phis_REF
    phil_star = phil_phys / phil_REF

    T_phys_detached = T_phys
    YH2O_phys_detached = YH2O_phys
    p_phys_detached = p_phys


    mu_wat = torch_polyval(POLY_MU_H2O, T_phys_detached)
    mu_hyd = torch_polyval(POLY_MU_H2,  T_phys_detached)
    k_H2   = torch_polyval(POLY_K_H2,   T_phys_detached)
    k_H2O  = torch_polyval(POLY_K_H2O,  T_phys_detached)

    M_n_mix = 1.0 / ((YH2O_phys_detached / 0.018) + ((1.0 - YH2O_phys_detached) / 0.002016))
    x_H2O   = (YH2O_phys_detached / 0.018) * M_n_mix
    x_H2    = ((1.0 - YH2O_phys_detached) / 0.002016) * M_n_mix

    mu_phys = vectorized_binary_brokaw(
        T=T_phys_detached, x1=x_H2O, x2=x_H2,
        mu1=mu_wat, mu2=mu_hyd,
        MW1=18.0/1000.0, MW2=2.016/1000.0
    ).reshape_as(T_n)

    k_phys_fluid = vectorized_thermal_conductivity(
        T=T_phys_detached, P=None, Y_H2O=YH2O_phys_detached,
        mu_H2=mu_hyd, mu_H2O=mu_wat,
        k_H2=k_H2, k_H2O=k_H2O
    ).reshape_as(T_n)

    rho_phys_fluid = (p_phys_detached * M_n_mix / (R_u * T_phys_detached))
    # rho_phys_solid = 7740 * (1 - por)
    # rho_phys_eff = rho_phys_fluid + rho_phys_solid

    cp_phys_fluid = cp_mixture_mass_torch(T_phys_detached, YH2O_phys_detached, coeff_H2=H2_HIGH, coeff_H2O=H2O_HIGH) .reshape_as(T_n)
    cp_phys_solid = 595 * 7740 * (1-por)
    cp_phys_eff = (cp_phys_fluid * por) + cp_phys_solid

    c_eff = (rho_phys_fluid * cp_phys_fluid * por) + (7740 * 595 * (1-por))

    k_phys_electrode = (por * k_phys_fluid) + ((1-por) * 6.23)

    du_dx_n    = dn["u_x"]
    du_dy_n    = dn["u_y"]
    dv_dx_n    = dn["v_x"]
    dv_dy_n    = dn["v_y"]
    dp_dx_n    = dn["p_x"]
    dp_dy_n    = dn["p_y"]
    dYH2O_dx_n = dn["Y_x"]
    dYH2O_dy_n = dn["Y_y"]
    dT_dx_n    = dn["T_x"]
    dT_dy_n    = dn["T_y"]

    du_dxx_n    = dn["u_xx"]
    du_dyy_n    = dn["u_yy"]
    du_dxy_n    = dn["u_xy"]
    dv_dxx_n    = dn["v_xx"]
    dv_dyy_n    = dn["v_yy"]
    dv_dxy_n    = dn["v_xy"]
    dYH2O_dxx_n = dn["Y_xx"]
    dYH2O_dyy_n = dn["Y_yy"]
    dT_dxx_n    = dn["T_xx"]
    dT_dyy_n    = dn["T_yy"]
    dphil_dxx_n = dn["phil_xx"]
    dphil_dyy_n = dn["phil_yy"]
    dphis_dxx_n = dn["phis_xx"]
    dphis_dyy_n = dn["phis_yy"]


    dustar_dxstar = du_dx_n * (u_SCALE_electrode / u_REF)
    dustar_dystar = du_dy_n * (u_SCALE_electrode / u_REF)
    dvstar_dxstar = dv_dx_n * (_s_v / u_REF)
    dvstar_dystar = dv_dy_n * (_s_v / u_REF)
    dpstar_dxstar = dp_dx_n * (p_SCALE_electrode / p_REF)
    dpstar_dystar = dp_dy_n * (p_SCALE_electrode / p_REF)
    dYH2Ostar_dxstar = dYH2O_dx_n * (Y_H2O_SCALE_electrode / Y_REF)
    dYH2Ostar_dystar = dYH2O_dy_n * (Y_H2O_SCALE_electrode / Y_REF)
    dTstar_dxstar = dT_dx_n * (T_SCALE_electrode / T_REF)
    dTstar_dystar = dT_dy_n * (T_SCALE_electrode / T_REF)

    du_dxx_star = du_dxx_n * (u_SCALE_electrode / u_REF)
    du_dyy_star = du_dyy_n * (u_SCALE_electrode / u_REF)
    du_dxdy_star = du_dxy_n * (u_SCALE_electrode / u_REF)
    dv_dxx_star = dv_dxx_n * (_s_v / u_REF)
    dv_dyy_star = dv_dyy_n * (_s_v / u_REF)
    dv_dxdy_star = dv_dxy_n * (_s_v / u_REF)
    dYH2O_dxx_star = dYH2O_dxx_n * (Y_H2O_SCALE_electrode / Y_REF)
    dYH2O_dyy_star = dYH2O_dyy_n * (Y_H2O_SCALE_electrode / Y_REF)
    dT_dxx_star = dT_dxx_n * (T_SCALE_electrode / T_REF)
    dT_dyy_star = dT_dyy_n * (T_SCALE_electrode / T_REF)
    dphil_dxx_star = dphil_dxx_n * (_s_phil / PHI_REF)
    dphil_dyy_star = dphil_dyy_n * (_s_phil / PHI_REF)
    dphis_dxx_star = dphis_dxx_n * (_s_phis / PHI_REF)
    dphis_dyy_star = dphis_dyy_n * (_s_phis / PHI_REF)

    # kinetics inputs: detached copies of T, Y, p when KINETICS_MOVE_PHI_ONLY (see the flag)
    if KINETICS_MOVE_PHI_ONLY:
        T_k, Y_k, p_k = T_phys.detach(), YH2O_phys.detach(), p_phys.detach()
    else:
        T_k, Y_k, p_k = T_phys, YH2O_phys, p_phys
    ph2 = (((1 - Y_k) / M_H2) / (((1 - Y_k) / M_H2)+ (Y_k / M_H2O))) * p_k
    ph2o = ((Y_k / M_H2O) / (((1 - Y_k) / M_H2)+ (Y_k / M_H2O))) * p_k
    delta_H = _eval_enthalpy(H2_HIGH, T_k) - _eval_enthalpy(H2O_HIGH, T_k)
    delta_S = _eval_entropy(H2_HIGH, T_k) - _eval_entropy(H2O_HIGH, T_k)
    delta_G = delta_H - (T_k * delta_S)
    Eeqref = (-0.5*delta_G/F) - EEQ_RHE
    Eeq = Eeqref - (R_u*T_k/(2*F))*torch.log(ph2/ph2o)
    eta_phys = phis_phys - phil_phys - Eeq

    aspect_ratio = y_REF / x_REF
    # asymmetric Butler-Volmer: i0*(exp(aa*F*eta/RT) - exp(-ac*F*eta/RT)); each exponent clamped
    bv_a = torch.clamp( calphaa * F * eta_phys / (R_u * T_k), min=-15, max=15)
    bv_c = torch.clamp(-calphac * F * eta_phys / (R_u * T_k), min=-15, max=15)
    iloc = iexcat * (torch.exp(bv_a) - torch.exp(bv_c))
    iv = avc * iloc
    Etherm = (-0.5 * delta_H / F) - EEQ_RHE          # reaction heat voltage, was a constant 0.34 V
    Qrev = iv * (phis_phys - phil_phys - eta_phys - Etherm)
    Qirev = iv * eta_phys
    Qmass_cont = -0.5 * iv * (M_H2 - M_H2O) / 96485
    Q_energy = Qrev + Qirev


    uW_x, uW_y = knudsen_wall_velocity(YH2O_phys, p_phys, T_phys,
                                       dYH2Ostar_dxstar * Y_REF / x_REF, dYH2Ostar_dystar * Y_REF / y_REF,
                                       dpstar_dxstar * p_REF / x_REF, dpstar_dystar * p_REF / y_REF)
    rho_star  = rho_phys_fluid / rhoref                          # rho / rho_ref
    inv_Re    = mu_phys / (rhoref * u_REF * y_REF)               # 1/Re = mu / (rho_ref u_REF y_REF)
    inv_Da    = y_REF ** 2 / perm                                # 1/Da = y_REF^2 / kappa
    Qm_star   = (2 * Qmass_cont / por**2 - Qmass_cont) * y_REF / (rhoref * u_REF)   # (Qm/eps^2 - tcs.Qmass) y_REF/(rho_ref u_REF)
    uWx_star, uWy_star = uW_x / u_REF, uW_y / u_REF


    # species transport
    Mn_tcs  = 1.0 / (YH2O_phys / M_H2O_TCS + (1.0 - YH2O_phys) / M_H2_TCS)
    rho_tcs = p_phys * Mn_tcs / (R_u * T_phys)                                    # tcs.rho
    DK_H2O  = (D_PORE / 3) * torch.sqrt(8 * R_u * T_phys / (np.pi * M_H2O_TCS))
    DK_H2   = (D_PORE / 3) * torch.sqrt(8 * R_u * T_phys / (np.pi * M_H2_TCS))
    D_H2O   = FG / (1 / D_BULK + 1 / DK_H2O)                                     # tcs.Df_w1xx
    D_H2    = FG / (1 / D_BULK + 1 / DK_H2)                                      # tcs.Df_w3xx
    G_sp    = YH2O_phys * D_H2 / M_H2O_TCS + (1 - YH2O_phys) * D_H2O / M_H2_TCS
    K_sp    = rho_tcs * Mn_tcs * G_sp
    dG_dY   = D_H2 / M_H2O_TCS - D_H2O / M_H2_TCS
    dG_dT   = (YH2O_phys * D_H2 / M_H2O_TCS * D_H2 / (FG * DK_H2)                
               + (1 - YH2O_phys) * D_H2O / M_H2_TCS * D_H2O / (FG * DK_H2O)) / (2 * T_phys)
    a_M     = 1 / M_H2O_TCS - 1 / M_H2_TCS
   
    dlnK_dxstar = (dpstar_dxstar / p_star - dTstar_dxstar / T_star - 2 * Mn_tcs * a_M * Y_REF * dYH2Ostar_dxstar
                   + (dG_dY * Y_REF * dYH2Ostar_dxstar + dG_dT * T_REF * dTstar_dxstar) / G_sp)
    dlnK_dystar = (dpstar_dystar / p_star - dTstar_dystar / T_star - 2 * Mn_tcs * a_M * Y_REF * dYH2Ostar_dystar
                   + (dG_dY * Y_REF * dYH2Ostar_dystar + dG_dT * T_REF * dTstar_dystar) / G_sp)
    Qmass_tcs = 0.5 * iv * (M_H2O_TCS - M_H2_TCS) / F                            # tcs.Qmass
    R_w1      = 0.5 * M_H2O_TCS * iv / F                                         # tcs.Qmass - tcs.R_w3
    rho_tcs_star = rho_tcs / rhoref
    inv_Pe_Y  = K_sp / (rhoref * u_REF * y_REF)                  # 1/Pe = K / (rho_ref u_REF y_REF)
    Qs_star   = Qmass_tcs * y_REF / (rhoref * u_REF)
    Rw_star   = R_w1 * y_REF / (rhoref * u_REF * Y_REF)

    # ionic and electronic
    G_l     = sigma_l * PHI_REF / (IV_REF * y_REF ** 2)
    G_s     = sigma_s * PHI_REF / (IV_REF * y_REF ** 2)
    iv_star = iv / IV_REF

    # energy
    rhocp_star = rho_phys_fluid * cp_phys_fluid / (rhoref * cpref)
    inv_Peth   = k_phys_electrode / (rhoref * cpref * u_REF * y_REF)   # 1/Pe_th = k_eff / (rho_ref cp_ref u_REF y_REF)
    Qe_star    = Q_energy * y_REF / (rhoref * cpref * u_REF * T_REF)
  
    return {
      
        "continuity": {
            "u_x":             aspect_ratio * dustar_dxstar,
            "v_y":             dvstar_dystar,
            "mass source":    -(2 * Qmass_cont * y_REF) / (rho_phys_fluid * u_REF),
        },
        # viscous pieces: div of (1/Re)/eps (grad u* + grad u*^T - 2/3 div(u*) I)
        "momentum_x": {
            "conv u*u_x":      rho_star * aspect_ratio * u_star * dustar_dxstar / por**2,
            "conv v*u_y":      rho_star * v_star * dustar_dystar / por**2,
            "pressure p_x":    aspect_ratio * dpstar_dxstar,
            "visc u_xx":      -inv_Re * (4.0 / 3.0) * aspect_ratio**2 * du_dxx_star / por,
            "visc u_yy":      -inv_Re * du_dyy_star / por,
            "visc v_xy":      -inv_Re * (1.0 / 3.0) * aspect_ratio * dv_dxdy_star / por,
            "Darcy":           inv_Re * inv_Da * u_star,
            "Knudsen slip":    inv_Re * inv_Da * FG * uWx_star,      
            "mass source":     Qm_star * u_star,
        },
        "momentum_y": {
            "conv u*v_x":      rho_star * aspect_ratio * u_star * dvstar_dxstar / por**2,
            "conv v*v_y":      rho_star * v_star * dvstar_dystar / por**2,
            "pressure p_y":    dpstar_dystar,
            "visc v_xx":      -inv_Re * aspect_ratio**2 * dv_dxx_star / por,
            "visc v_yy":      -inv_Re * (4.0 / 3.0) * dv_dyy_star / por,
            "visc u_xy":      -inv_Re * (1.0 / 3.0) * aspect_ratio * du_dxdy_star / por,
            "Darcy":           inv_Re * inv_Da * v_star,
            "Knudsen slip":    inv_Re * inv_Da * FG * uWy_star,      
            "mass source":     Qm_star * v_star,
        },
        "ionic": {
            "-G_l*phil_xx":   -G_l * aspect_ratio**2 * dphil_dxx_star,
            "-G_l*phil_yy":   -G_l * dphil_dyy_star,
            "BV source -iv":  -iv_star,
        },
        "electronic": {
            "-G_s*phis_xx":   -G_s * aspect_ratio**2 * dphis_dxx_star,
            "-G_s*phis_yy":   -G_s * dphis_dyy_star,
            "BV source +iv":   iv_star,
        },
        "species": {
            "conv u*Y_x":      rho_tcs_star * aspect_ratio * u_star * dYH2Ostar_dxstar,
            "conv v*Y_y":      rho_tcs_star * v_star * dYH2Ostar_dystar,
            "diff Y_xx":      -inv_Pe_Y * aspect_ratio**2 * dYH2O_dxx_star,
            "diff Y_yy":      -inv_Pe_Y * dYH2O_dyy_star,
            "diff grad K":    -inv_Pe_Y * (aspect_ratio**2 * dlnK_dxstar * dYH2Ostar_dxstar
                                           + dlnK_dystar * dYH2Ostar_dystar),
            "mass source":     Qs_star * YH2O_star,
            "reaction":       -Rw_star,
        },
        "energy": {
            "conv u*T_x":      rhocp_star * aspect_ratio * u_star * dTstar_dxstar,
            "conv v*T_y":      rhocp_star * v_star * dTstar_dystar,
            "cond T_xx":      -inv_Peth * aspect_ratio**2 * dT_dxx_star,
            "cond T_yy":      -inv_Peth * dT_dyy_star,
            "heat source":    -Qe_star,
        },
    }


def pde_electrode(x, y_pred):
    dn = {
        "u_x":     dde.grad.jacobian(y_pred, x, i=0, j=0),
        "u_y":     dde.grad.jacobian(y_pred, x, i=0, j=1),
        "v_x":     dde.grad.jacobian(y_pred, x, i=1, j=0),
        "v_y":     dde.grad.jacobian(y_pred, x, i=1, j=1),
        "p_x":     dde.grad.jacobian(y_pred, x, i=2, j=0),
        "p_y":     dde.grad.jacobian(y_pred, x, i=2, j=1),
        "Y_x":     dde.grad.jacobian(y_pred, x, i=3, j=0),
        "Y_y":     dde.grad.jacobian(y_pred, x, i=3, j=1),
        "T_x":     dde.grad.jacobian(y_pred, x, i=4, j=0),
        "T_y":     dde.grad.jacobian(y_pred, x, i=4, j=1),
        "u_xx":    dde.grad.hessian(y_pred, x, component=0, i=0, j=0),
        "u_yy":    dde.grad.hessian(y_pred, x, component=0, i=1, j=1),
        "u_xy":    dde.grad.hessian(y_pred, x, component=0, i=0, j=1),
        "v_xx":    dde.grad.hessian(y_pred, x, component=1, i=0, j=0),
        "v_yy":    dde.grad.hessian(y_pred, x, component=1, i=1, j=1),
        "v_xy":    dde.grad.hessian(y_pred, x, component=1, i=0, j=1),
        "Y_xx":    dde.grad.hessian(y_pred, x, component=3, i=0, j=0),
        "Y_yy":    dde.grad.hessian(y_pred, x, component=3, i=1, j=1),
        "T_xx":    dde.grad.hessian(y_pred, x, component=4, i=0, j=0),
        "T_yy":    dde.grad.hessian(y_pred, x, component=4, i=1, j=1),
        "phil_xx": dde.grad.hessian(y_pred, x, component=5, i=0, j=0),
        "phil_yy": dde.grad.hessian(y_pred, x, component=5, i=1, j=1),
        "phis_xx": dde.grad.hessian(y_pred, x, component=6, i=0, j=0),
        "phis_yy": dde.grad.hessian(y_pred, x, component=6, i=1, j=1),
    }
    raw = {eq: sum(t.values()) for eq, t in electrode_terms(x, y_pred, dn).items()}
    keep = {eq: pde_keep_points(eq, x.detach()) for eq in raw}

    continuity      = raw["continuity"] * keep["continuity"] / CONT_SCALE_ELECTRODE
    momentum_x      = raw["momentum_x"] * keep["momentum_x"] / MOMX_SCALE_ELECTRODE
    momentum_y      = raw["momentum_y"] * keep["momentum_y"] / MOMY_SCALE_ELECTRODE
    ionic_cons      = raw["ionic"]      * keep["ionic"]      / CHARGE_SCALE_ELECTRODE
    electronic_cons = raw["electronic"] * keep["electronic"] / CHARGE_SCALE_ELECTRODE
    species_H2O     = raw["species"]    * keep["species"]    / SPECIES_SCALE_ELECTRODE
    energy          = raw["energy"]     * keep["energy"]     / ENERGY_SCALE_ELECTRODE
    return [continuity, momentum_x, momentum_y, ionic_cons, electronic_cons, species_H2O, energy]



RUN_TERM_AUDIT   = False    
STOP_AFTER_AUDIT = False  
AUDIT_CSV        = "checkpoints_electrode_msffnn/pde_term_orders.csv"


PDE_MASK = {"momentum_x": (5, 1, 8), "momentum_y": (5, 1, 8), "species": (0, 1, 0)}

def pde_keep(eq, ny, nx, edge):
    """bool [ny, nx] (row 0 = channel interface, row -1 = membrane): where eq's residual counts."""
    a, b, c = PDE_MASK.get(eq, (0, 0, 0))
    m = np.zeros((ny, nx), dtype=bool)
    m[edge + a: ny - edge - b, edge + c: nx - edge - c] = True
    return m


PDE_EDGE = 1
NX_GRID = len(np.unique(np.round(electrode_param[:, 0], 10)))     # 241
NY_GRID = len(np.unique(np.round(electrode_param[:, 1], 10)))     # 81

def pde_keep_points(eq, x):
    a, b, c = PDE_MASK.get(eq, (0, 0, 0))
    hx, hy, tol = 1.0 / (NX_GRID - 1), 1.0 / (NY_GRID - 1), 1e-6
    xn, yn = x[:, 0:1], x[:, 1:2]
    inside = ((yn >= (PDE_EDGE + a) * hy - tol) & (yn <= 1.0 - (PDE_EDGE + b) * hy + tol) &
              (xn >= (PDE_EDGE + c) * hx - tol) & (xn <= 1.0 - (PDE_EDGE + c) * hx + tol))
    return inside.to(x.dtype)

def _fd_d2(f, h, axis):
    f = np.moveaxis(f, axis, 0)
    out = np.empty_like(f)
    out[1:-1] = (f[2:] - 2 * f[1:-1] + f[:-2]) / h**2
    out[0]    = (2 * f[0]  - 5 * f[1]  + 4 * f[2]  - f[3])  / h**2
    out[-1]   = (2 * f[-1] - 5 * f[-2] + 4 * f[-3] - f[-4]) / h**2
    return np.moveaxis(out, 0, axis)

def audit_pde_term_orders(voltages=CASES, edge=1, csv_path=AUDIT_CSV):
    stats = []
    for tag, V in voltages.items():
        d = np.loadtxt(f"{DATA_DIR}/2D_electrode_linear_{V}.txt", skiprows=SKIPROWS)
        xr, yr = np.round(d[:, 0], 10), np.round(d[:, 1], 10)
        ux, uy = np.unique(xr), np.unique(yr)
        assert len(ux) * len(uy) == len(d), f"{tag}: not a full regular grid ({len(ux)}x{len(uy)} vs {len(d)} rows)"
        G = np.empty((len(ux), len(uy), d.shape[1]))
        G[np.searchsorted(ux, xr), np.searchsorted(uy, yr)] = d         

        vn = float(ncV(V))
        hx = (ux[-1] - ux[0]) / (len(ux) - 1) / x_SCALE_electrode       # grid spacing in x_n
        hy = (uy[-1] - uy[0]) / (len(uy) - 1) / y_SCALE_electrode       # grid spacing in y_n
        out_n = {   # same normalization as the training targets
            "u":    nc(G[..., 2], u_min_electrode, u_SCALE_electrode),
            "v":    pv_norm(G[..., 3], vn, S_V, M_V),
            "p":    nc(G[..., 4], p_min_electrode, p_SCALE_electrode),
            "Y":    nc(G[..., 5], Y_H2O_min_electrode, Y_H2O_SCALE_electrode),
            "T":    nc(G[..., 6], T_min_electrode, T_SCALE_electrode),
            "phil": pv_norm(G[..., 7], vn, S_PHIL, M_PHIL),
            "phis": pv_norm(G[..., 8], vn, S_PHIS, M_PHIS),
        }
        dn = {}
        for name, f in out_n.items():
            f = f.astype(np.float64)
            dn[name + "_x"]  = np.gradient(f, hx, axis=0, edge_order=2)
            dn[name + "_y"]  = np.gradient(f, hy, axis=1, edge_order=2)
            dn[name + "_xx"] = _fd_d2(f, hx, axis=0)
            dn[name + "_yy"] = _fd_d2(f, hy, axis=1)
            dn[name + "_xy"] = np.gradient(dn[name + "_x"], hy, axis=1, edge_order=2)

        inner = (slice(edge, -edge), slice(edge, -edge)) if edge else (slice(None), slice(None))
        col = lambda a: torch.tensor(np.asarray(a)[inner].reshape(-1, 1), dtype=torch.float32)
        x_t = torch.cat([col(nc(G[..., 0], x_min_electrode, x_SCALE_electrode)),
                         col(nc(G[..., 1], y_min_electrode, y_SCALE_electrode)),
                         col(np.full(G.shape[:2], vn))], dim=1)
        y_t = torch.cat([col(out_n[k]) for k in ["u", "v", "p", "Y", "T", "phil", "phis"]], dim=1)
        with torch.no_grad():
            terms = electrode_terms(x_t, y_t, {k: col(a) for k, a in dn.items()})

        for eq, tt in terms.items():
            tt = {**tt, "residual (sum)": sum(tt.values())}
            keep = pde_keep(eq, len(uy), len(ux), edge).T[inner].ravel()     
            for term, t in tt.items():
                a = np.abs(t.cpu().numpy().ravel())[keep]
                stats.append(dict(eq=eq, term=term, tag=tag, V=V,
                                  rms=float(np.sqrt(np.mean(a**2))), median=float(np.median(a)),
                                  p99=float(np.percentile(a, 99)), max=float(a.max())))

    df = pd.DataFrame(stats)

    tags = list(voltages)
    print("\n" + "=" * 30)
    print("PDE term orders on COMSOL data: RMS |term| over the grid interior (all *_SCALE_ELECTRODE = 1)")
    print(f"u_REF={u_REF:.3e} m/s, x_REF={x_REF:.3e} m, y_REF={y_REF:.3e} m, aspect={y_REF / x_REF:.3e}, "
          f"1/Re_ref={_inv_Re_ref:.3e}, 1/Da={_inv_Da_ref:.3e}")
    print("=" * 30)
    print("terms sorted largest first; '/dominant' = term's largest RMS over voltages / the dominant term's")
    for eq in df["eq"].unique():
        sub = df[df["eq"] == eq]
        peak = sub.groupby("term", sort=False)["rms"].max()             # largest RMS over voltages
        terms_peak = peak.drop("residual (sum)").sort_values(ascending=False)
        dom = terms_peak.index[0]
        print(f"\n-- {eq} " + "-" * 60)
        print(f"{'term':20s}" + "".join(f"{t:>12s}" for t in tags) + f"{'max|term|':>12s}{'/dominant':>11s}")
        for term in list(terms_peak.index) + ["residual (sum)"]:
            r = sub[sub["term"] == term].set_index("tag")
            print(f"{term:20s}" + "".join(f"{r.loc[t, 'rms']:>12.2e}" for t in tags)
                  + f"{r['max'].max():>12.2e}{peak[term] / peak[dom]:>11.2e}")
        print(f"   dominant: {dom}  (largest RMS over voltages = {peak[dom]:.2e})")

    print("\n" + "=" * 30)
    print("SUMMARY  (RMS over the grid interior; each range is min..max over the voltages)")
    print(f"{'equation':12s}{'dominant term':22s}{'dominant RMS':>24s}{'residual RMS':>24s}{'resid / largest':>20s}")
    for eq in df["eq"].unique():
        sub = df[df["eq"] == eq]
        terms_only = sub[sub["term"] != "residual (sum)"]
        dom = terms_only.groupby("term")["rms"].max().idxmax()
        d_rms = sub[sub["term"] == dom]["rms"]
        r_rms = sub[sub["term"] == "residual (sum)"].set_index("tag")["rms"]
        ratio = r_rms / terms_only.groupby("tag")["rms"].max()
        print(f"{eq:12s}{dom:22s}{d_rms.min():>12.2e}..{d_rms.max():<10.2e}"
              f"{r_rms.min():>12.2e}..{r_rms.max():<10.2e}{ratio.min():>10.3f}..{ratio.max():<8.3f}")
    try:
        df.to_csv(csv_path, index=False)
        print(f"\n[audit] full stats (rms/median/p99/max per term & voltage) -> {csv_path}")
    except PermissionError:
        print(f"\n[audit] could not write {csv_path} (open in another program?) -- stats not saved")
    return df

if RUN_TERM_AUDIT:
    term_orders = audit_pde_term_orders()
    if STOP_AFTER_AUDIT:
        print("[audit] STOP_AFTER_AUDIT = True -> exiting before training.")
        raise SystemExit(0)
    
# def build_interface_data(electrode_param, bottom_fraction=0.03, n_pts=1500, seed=21):
#     np.random.seed(seed)
#     y_lo = electrode_param[:, 1].min()
#     Ly   = electrode_param[:, 1].max() - y_lo
#     y_cut = y_lo + bottom_fraction * Ly
#     band = electrode_param[electrode_param[:, 1] <= y_cut]
#     n = min(n_pts, len(band))
#     idx = np.random.choice(len(band), n, replace=False)
#     sub = band[idx]
#     xy = np.column_stack([
#         nc(sub[:, 0], x_min_electrode, x_SCALE_electrode),
#         nc(sub[:, 1], y_min_electrode, y_SCALE_electrode),
#         ncV(sub[:, 9])
#     ]).astype(np.float32)
#     u  = nc(sub[:, 2], u_min_electrode, u_SCALE_electrode)[:, None].astype(np.float32)
#     v  = pv_norm(sub[:, 3], ncV(sub[:, 9]), S_V, M_V)[:, None].astype(np.float32)
#     print(f"Interface supervision: {n} u,v points in bottom {bottom_fraction*100:.1f}%")
#     return xy, u, v
def build_interface_data(electrode_param, bottom_fraction=0.03, n_pts=1500, 
                         seed=21, x_margin=0.05):

    np.random.seed(seed)
    y_lo = electrode_param[:, 1].min()
    Ly   = electrode_param[:, 1].max() - y_lo
    y_cut = y_lo + bottom_fraction * Ly
    
    # Strip left/right edges
    x_lo = electrode_param[:, 0].min()
    Lx   = electrode_param[:, 0].max() - x_lo
    x_left  = x_lo + x_margin * Lx
    x_right = x_lo + (1 - x_margin) * Lx
    
    band = electrode_param[
        (electrode_param[:, 1] <= y_cut) &
        (electrode_param[:, 0] >= x_left) &
        (electrode_param[:, 0] <= x_right)
    ]
    
    n = min(n_pts, len(band))
    idx = np.random.choice(len(band), n, replace=False)
    sub = band[idx]
    xy = np.column_stack([
        nc(sub[:, 0], x_min_electrode, x_SCALE_electrode),
        nc(sub[:, 1], y_min_electrode, y_SCALE_electrode),
        ncV(sub[:, 9])
    ]).astype(np.float32)
    u  = nc(sub[:, 2], u_min_electrode, u_SCALE_electrode)[:, None].astype(np.float32)
    v  = pv_norm(sub[:, 3], ncV(sub[:, 9]), S_V, M_V)[:, None].astype(np.float32)
    print(f"Interface supervision: {n} points in bottom {bottom_fraction*100:.1f}%, "
          f"x ∈ [{x_left*1e3:.2f}, {x_right*1e3:.2f}] mm")
    return xy, u, v

xy_interface, u_interface, v_interface = build_interface_data(
    electrode_param, bottom_fraction=0.03, n_pts=1200
)

bc_u_interface = dde.icbc.PointSetBC(xy_interface, u_interface, component=0)
bc_v_interface = dde.icbc.PointSetBC(xy_interface, v_interface, component=1)


def load_training_data(domain, num=10000,
                       n_left=1, n_right=1, n_bottom=1, n_top=1,
                       include_boundary=False,
                       decimals=10):

    raw = electrode_param

    if include_boundary:
        sampled = raw
    else:
        
        x_rounded = np.round(raw[:, 0], decimals=decimals)
        y_rounded = np.round(raw[:, 1], decimals=decimals)

        ux = np.sort(np.unique(x_rounded))
        uy = np.sort(np.unique(y_rounded))

        # Slice semantics: n_left = 10 removes exactly 10 columns
        x_keep = ux[n_left : len(ux) - n_right] if n_right > 0 else ux[n_left:]
        y_keep = uy[n_bottom : len(uy) - n_top] if n_top   > 0 else uy[n_bottom:]

       
        mask = np.isin(x_rounded, x_keep) & np.isin(y_rounded, y_keep)
        sampled = raw[mask]

        assert len(sampled) > 0, (
            f'Stripping removed all points! '
            f'grid is {len(ux)} x {len(uy)}, stripping '
            f'n_left={n_left}, n_right={n_right}, n_bottom={n_bottom}, n_top={n_top}'
        )
        print(f'[{domain}] grid {len(ux)} x {len(uy)} → kept {len(x_keep)} x {len(y_keep)} '
              f'(removed {len(ux)-len(x_keep)} cols, {len(uy)-len(y_keep)} rows) '
              f'= {len(sampled)} points')

    N_avail = len(sampled)
    if num > N_avail:
        print(f'[{domain}] requested {num} but only {N_avail} available → using all')
        num = N_avail
    idx = np.random.choice(N_avail, num, replace=False)
    sub = sampled[idx]

    if domain == 'electrode':
        ob_xy = np.column_stack([nc(sub[:, 0], x_min_electrode, x_SCALE_electrode),
                             nc(sub[:, 1], y_min_electrode, y_SCALE_electrode),
                             ncV(sub[:, 9])])   
        ob_u    = nc(sub[:, 2], u_min_electrode,     u_SCALE_electrode)[:, None]
        ob_v    = pv_norm(sub[:, 3], ncV(sub[:, 9]), S_V, M_V)[:, None]
        ob_p    = nc(sub[:, 4], p_min_electrode,     p_SCALE_electrode)[:, None]
        ob_YH2O = nc(sub[:, 5], Y_H2O_min_electrode, Y_H2O_SCALE_electrode)[:, None]
        ob_T    = nc(sub[:, 6], T_min_electrode,     T_SCALE_electrode)[:, None]
        # ob_T    = pv_norm(sub[:, 6], ncV(sub[:, 9]), S_T, M_T)[:, None]
        ob_phil = pv_norm(sub[:, 7], ncV(sub[:, 9]), S_PHIL, M_PHIL)[:, None]
        ob_phis = pv_norm(sub[:, 8], ncV(sub[:, 9]), S_PHIS, M_PHIS)[:, None]
        return (ob_xy.astype(np.float32), ob_u.astype(np.float32),
                ob_v.astype(np.float32), ob_p.astype(np.float32),
                ob_YH2O.astype(np.float32), ob_T.astype(np.float32),
                ob_phil.astype(np.float32), ob_phis.astype(np.float32))
    else:
        pass
    
# ── call it ───────────────────────────────────────────────────────────
(ob_xy_electrode, ob_u_electrode, ob_v_electrode, ob_p_electrode,
 ob_YH2O_electrode, ob_T_electrode, ob_phil_electrode, ob_phis_electrode) = load_training_data(
    domain='electrode',
    num      = N_INTERIOR,   
    n_left   = 0,     
    n_right  = 0,   
    n_bottom = 0,     
    n_top    = 0,    
    include_boundary=False
)


# interior supervision
comsol_bcs_electrode = [
    dde.icbc.PointSetBC(ob_xy_electrode, ob_u_electrode,   component=0),
    dde.icbc.PointSetBC(ob_xy_electrode, ob_v_electrode,   component=1),
    dde.icbc.PointSetBC(ob_xy_electrode, ob_p_electrode,   component=2),
    dde.icbc.PointSetBC(ob_xy_electrode, ob_YH2O_electrode, component=3),
    dde.icbc.PointSetBC(ob_xy_electrode, ob_T_electrode,    component=4),
    dde.icbc.PointSetBC(ob_xy_electrode, ob_phil_electrode, component=5),
    dde.icbc.PointSetBC(ob_xy_electrode, ob_phis_electrode, component=6),
    bc_u_interface,   # dense interface u supervision
    bc_v_interface,   # dense interface v supervision
]


all_bcs = comsol_bcs_electrode +  physics_bcs_electrode


exclude_pts = np.array([[0,0],[1,1],[0,1],[1,0]])
resampler = dde.callbacks.PDEPointResampler(period=100, pde_points=True, bc_points=False)

data_electrode = dde.data.PDE(
    space_domain_electrode,
    pde_electrode,
    physics_bcs_electrode + comsol_bcs_electrode,
    num_domain=4000,
    num_boundary=0,
    # exclusions=exclude_pts,
    anchors=np.vstack([ob_xy_electrode]),
    num_test=3000
)



_FIELD = {  # component index, (min, scale), unit
    "u": (0, (u_min_electrode, u_SCALE_electrode), "m/s"),
    "v": (1, (v_min_electrode, v_SCALE_electrode), "m/s"),
    "p": (2, (p_min_electrode, p_SCALE_electrode), "Pa"),
    "Y": (3, (Y_H2O_min_electrode, Y_H2O_SCALE_electrode), "-"),
    "T": (4, (T_min_electrode, T_SCALE_electrode), "K"),
    "phil": (5, (phil_min_electrode, phil_SCALE_electrode), "V"),
    "phis": (6, (phis_min_electrode, phis_SCALE_electrode), "V"),
}

# let us have a gradnorm class here
class GradNormBalancing(dde.callbacks.Callback):
    
    def __init__(self, group_slices, base_weights, alpha=0.9,
                 update_every=1000, eps=1e-12, verbose=True):
        super().__init__()
        self.group_slices = group_slices               
        self.base  = np.asarray(base_weights, np.float32)
        self.alpha = alpha                           
        self.update_every = update_every             
        self.eps = eps
        self.verbose = verbose
        self.lam = {g: 1.0 for g in group_slices}     

    def on_train_begin(self):
        n = len(self.model.train_state.loss_train)
        assert len(self.base) == n, f"base_weights has {len(self.base)}, loss has {n}"
        self._apply()

    def _apply(self):
        w = self.base.copy()
        for g, sl in self.group_slices.items():
            w[sl] *= self.lam[g]
        self.model.loss_weights = w.tolist()

    def on_epoch_end(self):
        step = self.model.train_state.step
        if step == 0 or step % self.update_every:
            return

        net    = self.model.net
        ts     = self.model.train_state
        params = [p for p in net.parameters() if p.requires_grad]

        
        saved = self.model.loss_weights
        self.model.loss_weights = None
        try:
            raw = self.model.outputs_losses_train(
                ts.X_train, ts.y_train, ts.train_aux_vars)[1]      
            base_t   = torch.as_tensor(self.base, dtype=raw.dtype, device=raw.device)
            weighted = raw * base_t                               

            norms = {}
            for g, sl in self.group_slices.items():
                Lg = weighted[sl].sum()
                grads = torch.autograd.grad(Lg, params, retain_graph=True,
                                            allow_unused=True)
                sq = sum((gr.detach()**2).sum() for gr in grads if gr is not None)
                norms[g] = float(torch.sqrt(sq)) + self.eps
        finally:
            self.model.loss_weights = saved                       

        total = sum(norms.values())                             
        for g in self.group_slices:
            lam_hat = total / norms[g]                            
            self.lam[g] = self.alpha*self.lam[g] + (1-self.alpha)*lam_hat   
        self._apply()

        if self.verbose:
            print(f"[gradnorm {step}] " + "  ".join(
                f"{g}: lam={self.lam[g]:.3g} (|grad|={norms[g]:.2e})"
                for g in self.group_slices))

class PhysL2Metric(dde.callbacks.Callback):
    def __init__(self, xy, true_n, component, scale, unit, label="", display_every=1000):
        super().__init__()
        self.xy = xy
        self.true_n = true_n
        self.c = component
        self.scale = float(scale)          
        self.unit = unit
        self.label = label
        self.display_every = display_every
        self.field_spread = float(np.std(true_n) * self.scale) 
 
    def on_epoch_end(self):
        step = self.model.train_state.step
        if step % self.display_every:
            return
        pred_n = self.model.predict(self.xy)[:, self.c:self.c + 1]
        err_phys = (pred_n - self.true_n) * self.scale          
        rmse = float(np.sqrt(np.mean(err_phys ** 2)))
        mx   = float(np.max(np.abs(err_phys)))
        rng_rel = rmse / self.scale * 100                        
        print(f"   [step {step}] {self.label}: RMSE={rmse:.3g}{self.unit}  "
              f"max={mx:.3g}{self.unit}  (range-rel {rng_rel:.2f}%, "
              f"true spread {self.field_spread:.3g}{self.unit})")
 
_FIELD_TARGET = {"u": ob_u_electrode, "v": ob_v_electrode, "p": ob_p_electrode,
                 "Y": ob_YH2O_electrode, "T": ob_T_electrode, "phil": ob_phil_electrode, "phis": ob_phis_electrode}
 
l2_trackers = []
for _tag, _V in CASES.items():
    _m = np.isclose(ob_xy_electrode[:, 2], float(ncV(_V)))         
    _xy = ob_xy_electrode[_m]
    for _f, (_comp, (_mn, _sc), _unit) in _FIELD.items():
        if _f in PV:
            _svals, _ = PV[_f]; _sc = float(np.interp(float(ncV(_V)), PV_KNOTS, _svals))
        _true = _FIELD_TARGET[_f][_m]
        l2_trackers.append(PhysL2Metric(_xy, _true, _comp, _sc, _unit,
                                         label=f"[{_tag} {_f}]", display_every=1000))

l2_tracker_u, l2_tracker_v, l2_tracker_p, l2_tracker_Y, l2_tracker_T = l2_trackers[-5:]


class InverseLossWeighting(dde.callbacks.Callback):
    def __init__(self, power=3.0, update_every=100):
        super().__init__()
        self.power = power
        self.update_every = update_every

    def on_train_begin(self):
        self.num_tasks = len(self.model.train_state.loss_train)
        
        if self.model.loss_weights is None:
            self.model.loss_weights = np.ones(self.num_tasks).tolist()

    def on_epoch_end(self):
        step = self.model.train_state.step
        
        if step % self.update_every == 0 and step > 0:
            current_losses = np.array(self.model.train_state.loss_train)
            
            inv_weights = 1.0 / (current_losses ** self.power + 1e-8)
            
            new_weights = (inv_weights / np.sum(inv_weights)) * self.num_tasks
           
            print(f"Updated weights: {new_weights}")
           
            
            self.model.loss_weights = new_weights.tolist()

class APINN_Callback(dde.callbacks.Callback):
    def __init__(self, alpha=5.0, update_every=100, ratio_threshold=10.0, base_weights=None):
        super().__init__()
        self.alpha = alpha
        self.update_every = update_every
        self.ratio_threshold = ratio_threshold
        self.base_weights = base_weights
        self.loss_history = []

    def on_train_begin(self):
        self.num_tasks = len(self.model.train_state.loss_train)
        
        if self.base_weights is None:
            self.base_weights = np.ones(self.num_tasks)
        else:
            self.base_weights = np.array(self.base_weights)
            
        self.model.loss_weights = self.base_weights.tolist()
        self.loss_history = [] 

    def on_epoch_end(self):
        step = self.model.train_state.step
        
        current_losses = np.array(self.model.train_state.loss_train)
        self.loss_history.append(current_losses)
        
        if len(self.loss_history) > self.update_every:
            self.loss_history.pop(0)
            
        if step % self.update_every == 0 and step > 0:
            V_bar = np.mean(self.loss_history, axis=0)
            
            max_V = np.max(V_bar)
            min_V = np.min(V_bar)
            
            if min_V < 1e-12:
                min_V = 1e-12
                
            ratio = max_V / min_V
            
            if ratio > self.ratio_threshold:
                R_j = (V_bar - min_V) / (max_V - min_V + 1e-12)
                
                lambda_j = 1.0 + (self.alpha * R_j)
                
                new_weights = self.base_weights * lambda_j
           
                print(f"APINN Update at Step {step}: New Weights={new_weights}")
           
                
                self.model.loss_weights = new_weights.tolist()


def output_transform_electrode(x, y):
    u_n     = y[:, 0:1]
    v_n     = y[:, 1:2]
    p_n     = y[:, 2:3]
    Y_H2O_n = torch.sigmoid(y[:, 3:4])
    T_n     = y[:, 4:5]
    phil_n  = y[:, 5:6]
    phis_n  = y[:, 6:7]
    return torch.cat([u_n, v_n, p_n, Y_H2O_n, T_n, phil_n, phis_n], dim=1)


import torch.nn as nn
from deepxde.nn.pytorch.nn import NN

class LiveLossPlot(dde.callbacks.Callback):

    PDE_NAMES  = ["Cont", "Mom-x", "Mom-y", "Ionic", "Elec", "Species", "Energy"]
    DATA_NAMES = ["u", "v", "p", "Y", "T", "phil", "phis", "u(intf)", "v(intf)"]
    PDE_IDX    = list(range(0, 7))
    DATA_IDX   = list(range(15, 24))

    def __init__(self, save_path="loss_live.png", update_every=50, phase_tags=None):
        super().__init__()
        self.save_path = save_path
        self.update_every = update_every
        self.steps = []
        self.losses = []
        self.totals = []                        

        self.phase_tags = list(phase_tags or [])
        self.phase_w = []                      
        self.h_steps, self.h_losses, self.h_totals, self.h_phase = [], [], [], []
        self._last = None                      

    def on_train_begin(self):
        
        raw = np.asarray(self.model.train_state.loss_train, dtype=float)
        w = self.model.loss_weights
        w = np.ones(len(raw)) if w is None else np.asarray(w, dtype=float)
        self.phase_w.append(w)
        self._record(self.model.train_state.step,
                     np.where(w != 0, raw / np.where(w != 0, w, 1.0), np.nan), float(np.sum(raw)))

    def _record(self, step, unweighted, total):
        self.h_steps.append(step)
        self.h_losses.append(np.asarray(unweighted, dtype=float))
        self.h_totals.append(total)
        self.h_phase.append(len(self.phase_w) - 1)
        self._last = self.model.train_state.loss_train

    def save_history(self, path):
       
        if not self.h_steps:
            return
        W, ph, L = np.array(self.phase_w), np.array(self.h_phase), np.array(self.h_losses)
        wL = np.nan_to_num(L) * W[ph]
        tags = [self.phase_tags[i] if i < len(self.phase_tags) else f"phase{i}" for i in range(len(W))]
        try:
            np.savez(path, steps=np.array(self.h_steps), phase=ph, phase_tags=np.array(tags), weights=W,
                     losses=L, pde=wL[:, :7].sum(1), bc=wL[:, 7:15].sum(1), data=wL[:, 15:].sum(1),
                     total=np.array(self.h_totals))
        except OSError as e:
            print(f"[LiveLossPlot] could not write {path}: {e}")

    @staticmethod
    def _add_total(ax, steps, total):
       
        axt = ax.twinx()
        ax.set_zorder(axt.get_zorder() + 1); ax.patch.set_visible(False)
        axt.semilogy(steps, total, color="black", lw=1.6, label="Total loss")
        axt.set_ylabel("Total loss")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = axt.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=2)

    def on_epoch_end(self):
        step = self.model.train_state.step
        raw = np.asarray(self.model.train_state.loss_train, dtype=float)
        total = float(np.sum(raw))          
        
        w = self.model.loss_weights
        if w is not None:
            w = np.asarray(w, dtype=float)
            raw = np.where(w != 0, raw / np.where(w != 0, w, 1.0), np.nan)

        
        if step == 1:
            print(f"[LiveLossPlot] callback alive. loss_train type={type(raw)}, "
                  f"len={len(raw)}, save_path={self.save_path}")
            print(f"[LiveLossPlot] first loss values: {raw}")

        self.steps.append(step)
        self.losses.append(list(raw))  
        self.totals.append(total)
        if self.model.train_state.loss_train is not self._last:  
            self._record(step, raw, total)

        if step % self.update_every != 0 or step == 0:
            return

        try:
            loss = np.array(self.losses)
            steps = np.array(self.steps)
            total = np.array(self.totals)
            n_terms = loss.shape[1]
            
            if n_terms < 24:
                print(f"[LiveLossPlot] ERROR: expected 24 loss terms, got {n_terms}. "
                      f"Check physics_bcs + comsol_bcs count.")
                return
            
            import matplotlib.pyplot as plt_save

            fig, (ax1, ax2) = plt_save.subplots(1, 2, figsize=(15, 5),
                                                 constrained_layout=True)
            for idx, name in zip(self.PDE_IDX, self.PDE_NAMES):
                ax1.semilogy(steps, loss[:, idx], label=name, lw=1.3)
            ax1.set_xlabel("Step"); ax1.set_ylabel("Loss (unweighted)")
            ax1.set_title(f"PDE residuals (step {step})")
            ax1.grid(alpha=0.3); self._add_total(ax1, steps, total)

            for idx, name in zip(self.DATA_IDX, self.DATA_NAMES):
                ax2.semilogy(steps, loss[:, idx], label=name, lw=1.3)
            ax2.set_xlabel("Step"); ax2.set_ylabel("Loss (unweighted)")
            ax2.set_title(f"COMSOL data losses (step {step})")
            ax2.grid(alpha=0.3); self._add_total(ax2, steps, total)

            fig.savefig(self.save_path, dpi=120, bbox_inches="tight")
            plt_save.close(fig)


        except Exception as e:
            import traceback
            print(f"[LiveLossPlot] FAILED at step {step}:")
            traceback.print_exc()

    def save_snapshot(self, path):
            """Force-save a plot to a specific path (call between curriculum phases)."""
            if len(self.losses) < 2:
                return
            try:
                loss = np.array(self.losses)
                steps = np.array(self.steps)
                total = np.array(self.totals)

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
                for idx, name in zip(self.PDE_IDX, self.PDE_NAMES):
                    ax1.semilogy(steps, loss[:, idx], label=name, lw=1.3)
                ax1.set_xlabel("Step"); ax1.set_ylabel("Loss (unweighted)")
                ax1.set_title(f"PDE residuals (step {steps[-1]:.0f})")
                ax1.grid(alpha=0.3); self._add_total(ax1, steps, total)

                for idx, name in zip(self.DATA_IDX, self.DATA_NAMES):
                    ax2.semilogy(steps, loss[:, idx], label=name, lw=1.3)
                ax2.set_xlabel("Step"); ax2.set_ylabel("Loss (unweighted)")
                ax2.set_title(f"COMSOL data losses (step {steps[-1]:.0f})")
                ax2.grid(alpha=0.3); self._add_total(ax2, steps, total)

                fig.savefig(path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                print(f"[LiveLossPlot] snapshot saved to {path}")
            except Exception as e:
                print(f"[LiveLossPlot] snapshot failed: {e}")
                plt.close('all')



def save_snapshot(self, path):
        """Force-save a plot to a specific path (call between curriculum phases)."""
        if len(self.losses) < 2:
            return
        try:
            loss = np.array(self.losses)
            steps = np.array(self.steps)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
            for idx, name in zip(self.PDE_IDX, self.PDE_NAMES):
                ax1.semilogy(steps, loss[:, idx], label=name, lw=1.3)
            ax1.set_xlabel("Step"); ax1.set_ylabel("Loss")
            ax1.set_title(f"PDE residuals (step {steps[-1]:.0f})")
            ax1.legend(fontsize=7, ncol=2); ax1.grid(alpha=0.3)

            for idx, name in zip(self.DATA_IDX, self.DATA_NAMES):
                ax2.semilogy(steps, loss[:, idx], label=name, lw=1.3)
            ax2.set_xlabel("Step"); ax2.set_ylabel("Loss")
            ax2.set_title(f"COMSOL data losses (step {steps[-1]:.0f})")
            ax2.legend(fontsize=7, ncol=2); ax2.grid(alpha=0.3)

            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"[LiveLossPlot] snapshot saved to {path}")
        except Exception as e:
            print(f"[LiveLossPlot] snapshot failed: {e}")
            plt.close('all')


class MsFFN(NN):
    
    N_SPATIAL = 2   

    def __init__(
        self,
        layer_sizes,
        activation,
        kernel_initializer,
        sigmas,
        dropout_rate=0,
    ):
        super().__init__()
        self.activation = dde.nn.activations.get(activation)
        self.dropout_rate = dropout_rate
        self.sigmas = sigmas
        self.n_params_in = layer_sizes[0] - self.N_SPATIAL   
        assert self.n_params_in >= 1, "expected input dim 3: (x, y, V)"

        
        self.fourier_B = nn.ParameterList()
        for sigma in self.sigmas:
            B = nn.Parameter(
                torch.randn(self.N_SPATIAL, layer_sizes[1] // 2) * sigma,
                requires_grad=False,
            )
            self.fourier_B.append(B)

        n_branches = len(sigmas)
        first_hidden_in = layer_sizes[1] * n_branches + self.n_params_in
        initializer = dde.nn.initializers.get(kernel_initializer)

        self.linears = nn.ModuleList()
        linear_first = nn.Linear(first_hidden_in, layer_sizes[2])
        initializer(linear_first.weight)
        nn.init.zeros_(linear_first.bias)
        self.linears.append(linear_first)

        for i in range(3, len(layer_sizes) - 1):
            linear = nn.Linear(layer_sizes[i - 1], layer_sizes[i])
            initializer(linear.weight)
            nn.init.zeros_(linear.bias)
            self.linears.append(linear)

        self.output_linear = nn.Linear(layer_sizes[-2], layer_sizes[-1])
        initializer(self.output_linear.weight)
        nn.init.zeros_(self.output_linear.bias)

    def forward(self, inputs):
        x = inputs
        if self._input_transform is not None:
            x = self._input_transform(x)

        xy = x[:, : self.N_SPATIAL]       
        vn = x[:, self.N_SPATIAL :]       

        fourier_outputs = []
        for B in self.fourier_B:
            proj = xy @ B                  
            fourier_outputs.append(torch.cat([torch.cos(proj), torch.sin(proj)], dim=1))

        h = torch.cat(fourier_outputs + [vn], dim=1)

        for linear in self.linears:
            h = self.activation(linear(h))
            if self.dropout_rate > 0 and self.training:
                h = torch.nn.functional.dropout(h, p=self.dropout_rate)

        y = self.output_linear(h)

        if self._output_transform is not None:
            y = self._output_transform(inputs, y)
        return y

layer_sizes = [3, 64, 64, 64, 64, 64, 64, 64, 7]

net_electrode = MsFFN(
        layer_sizes=layer_sizes,
        activation='swish',
        kernel_initializer='Glorot normal',
        sigmas=[1.0, 15.0],
        dropout_rate=0,
    )

net_electrode.regularizer = None
net_electrode.apply_output_transform(output_transform_electrode)

model_electrode = dde.Model(data_electrode, net_electrode)

n_params = sum(p.numel() for p in net_electrode.parameters())
print("=" * 30)
print(f'Network params: {n_params:,}')
print("=" * 30)


PDE_W_BASE  = [1.0, 1.0, 2.0, 5.0, 1.0, 1.0, 0.01]   
LOSS_TARGET = 1e-5
PDE_FLOOR   = [6.83102e-04, 3.97667e-04, 4.70181e-06, 2.70263e-04, 2.70342e-04, 2.90085e-05, 1.64014e-02]
PDE_W = [min(b, LOSS_TARGET / f) for b, f in zip(PDE_W_BASE, PDE_FLOOR)]
print("[pde weights] " + "  ".join(f"{n}: floor={f:.2e} w={w:.3g} (base {b:g})" for n, f, w, b in
      zip(["cont", "momx", "momy", "ionic", "electronic", "species", "energy"], PDE_FLOOR, PDE_W, PDE_W_BASE)))

def pde_w(mult):
   
    return [mult * w for w in PDE_W]


def physics_bc_weights():
    return [
        5.0,   # bc_u_electrode_left
        5.0,   # bc_u_electrode_right
        10.0,  # bc_u_electrode_membrane  (hard constraint u=0)
        5.0,   # bc_v_electrode_left
        5.0,   # bc_v_electrode_rght
        10.0,  # bc_v_membrane
        1.0,   # phil_membrane_dirichlet
        1.0,   # phis_channel_vals
    ]

def comsol_bc_weights():
    return [
        3.0,   # u_data       (was 20)
        1.0,   # v_data       (was 5)
        1.0,   # p_data
        1.0,   # Y_data
        1.0,   # T_data
        1.0,   # phil_data
        1.0,   # phis_data
        5.0,   # u_interface  (was 50 — still boosted, just not 50)
        3.0,   # v_interface  (was 15)
    ]

def build_weights(pde_mult):
    return pde_w(pde_mult) + physics_bc_weights() + comsol_bc_weights()

N_PDE  = 7
N_PHYS = len(physics_bcs_electrode)   # 8
N_DATA = len(comsol_bcs_electrode)    # 9

GROUP_SLICES = {
    "residual":   slice(0,               N_PDE),
    "physics_bc": slice(N_PDE,           N_PDE + N_PHYS),
    "data":       slice(N_PDE + N_PHYS,  N_PDE + N_PHYS + N_DATA),
}


curriculum = [
    
    dict(tag='p0_warmup',  pde_mult=1e-3, lr=1e-3, iters=15000),
    
    dict(tag='p1_ramp',    pde_mult=5e-3, lr=1e-3, iters=15000),
    dict(tag='p2_ramp',    pde_mult=2e-2, lr=5e-4, iters=20000),
    dict(tag='p3_ramp',    pde_mult=1e-1, lr=5e-4, iters=25000),
    dict(tag='p4_ramp',    pde_mult=5e-1, lr=2e-4, iters=25000),
    dict(tag='p5_full',    pde_mult=1.0,  lr=1e-4, iters=30000),
    
    dict(tag='p6_settle',  pde_mult=1.0,  lr=2e-5, iters=20000),
]

live_plot = LiveLossPlot(
    save_path="checkpoints_electrode_msffnn/loss_live.png",
    update_every=50,
    phase_tags=[c['tag'] for c in curriculum] + ['lbfgs']
)

for ph in curriculum:
    lw = build_weights(ph['pde_mult'])
    callbacks = [*l2_trackers, resampler, live_plot]
    
    print(f"\n{'='*50}")
    print(f"Phase {ph['tag']}: pde_mult={ph['pde_mult']}, lr={ph['lr']}")
    print(f"{'='*50}")
    
    model_electrode.compile('adam', lr=ph['lr'], loss_weights=lw)
    model_electrode.train(
        iterations=ph['iters'], display_every=50, batch_size=2000,
        callbacks=callbacks,
        model_save_path=f"checkpoints_electrode_msffnn/electrode_{ph['tag']}"
    )
    live_plot.save_snapshot(f"checkpoints_electrode_msffnn/loss_{ph['tag']}.png")
    live_plot.save_history("checkpoints_electrode_msffnn/loss_history.npz")


lw_lbfgs = build_weights(0.1)   

dde.optimizers.set_LBFGS_options(maxcor=100, ftol=0, gtol=1e-12, maxiter=5000, maxls=50)
model_electrode.compile('L-BFGS', loss_weights=lw_lbfgs)
losshistory, train_state = model_electrode.train(
    display_every=200,
    callbacks=[*l2_trackers, live_plot],
    model_save_path='checkpoints_electrode_msffnn/electrode_lbfgs'
)
live_plot.save_snapshot("checkpoints_electrode_msffnn/loss_lbfgs.png")
live_plot.save_history("checkpoints_electrode_msffnn/loss_history.npz")


# curriculum = [
#     # Phase 0: data-heavy warm-up (seed the field shapes)
#     dict(tag='p0_data_warmup', pde_mult=1e-3, lr=1e-3, iters=15000,
#          use_gradnorm=False),

#     # Phase 1-3: ramp PDEs with GradNorm active
#     dict(tag='p1_pde_ramp1', pde_mult=1e-2, lr=5e-4, iters=20000,
#          use_gradnorm=False),
#     dict(tag='p2_pde_ramp2', pde_mult=1e-1, lr=1e-4, iters=25000,
#          use_gradnorm=False),
#     dict(tag='p3_pde_full',  pde_mult=1.0,  lr=5e-5, iters=30000,
#          use_gradnorm=False),
# ]
# # One live_plot instance across ALL phases (accumulates the full history)

# live_plot = LiveLossPlot(
#     save_path="checkpoints_electrode_msffnn/loss_live.png",
#     update_every=50
# )

# for ph in curriculum:
#     lw = build_weights(ph['pde_mult'])
    
#     # Build callback list properly
#     callbacks = [*l2_trackers, resampler, live_plot]
    
#     # if ph.get('use_gradnorm', False):
#     #     gradnorm = GradNormBalancing(
#     #         group_slices=GROUP_SLICES,
#     #         base_weights=lw,
#     #         alpha=0.9,
#     #         update_every=500,
#     #     )
#     #     callbacks.append(gradnorm)
    
#     print(f"\n{'='*50}")
#     print(f"Phase {ph['tag']}: pde_mult={ph['pde_mult']}, lr={ph['lr']}, iters={ph['iters']}")
#     print(f"Callbacks: {[type(c).__name__ for c in callbacks]}")
#     print(f"{'='*50}")
    
#     model_electrode.compile('adam', lr=ph['lr'], loss_weights=lw)
#     model_electrode.train(
#         iterations=ph['iters'], display_every=50, batch_size=2000,
#         callbacks=callbacks,
#         model_save_path=f"checkpoints_electrode_msffnn/electrode_{ph['tag']}"
#     )
    
#     # Save a snapshot at the end of each phase
#     live_plot.save_snapshot(f"checkpoints_electrode_msffnn/loss_{ph['tag']}.png")

# # L-BFGS refinement
# lw = build_weights(1.0)
# model_electrode.compile('L-BFGS', loss_weights=lw)
# losshistory, train_state = model_electrode.train(
#     display_every=200,
#     callbacks=[*l2_trackers, live_plot],
#     model_save_path='checkpoints_electrode_msffnn/electrode_lbfgs'
# )
# live_plot.save_snapshot("checkpoints_electrode_msffnn/loss_lbfgs.png")
# dde.saveplot(losshistory, train_state, issave=True, isplot=True)
# N_PDE  = 7                                   # continuity, momx, momy, ionic, electronic, species, energy
# N_PHYS = len(physics_bcs_electrode)          # 8
# N_DATA = len(comsol_bcs_electrode)           # 9
# GROUP_SLICES = {
#     "residual":   slice(0,               N_PDE),
#     "physics_bc": slice(N_PDE,           N_PDE + N_PHYS),
#     "data":       slice(N_PDE + N_PHYS,  N_PDE + N_PHYS + N_DATA),
# }

# curriculum = [
#     dict(tag='p0_data_only', pde_mult=1e-3,  lr=1e-3, iters=20000),
#     dict(tag='p1_pde_1e-3',  pde_mult=1e-2, lr=1e-4, iters=20000),
#     dict(tag='p2_pde_1e-2',  pde_mult=1e-1, lr=5e-5, iters=20000),
#     dict(tag='p3_pde_1e-1',  pde_mult=1.0, lr=1e-5, iters=20000),
# ]

# for ph in curriculum:
#     lw = build_weights(ph['pde_mult'])
#     print("=" * 30)
#     # print(f"\n-- Phase {ph['tag']}: pde_mult={ph['pde_mult']}, "
#     #       f"lr={ph['lr']}, iters={ph['iters']} --")
#     # print("=" * 30)
#     model_electrode.compile('adam', lr=ph['lr'], loss_weights=lw)
#     gradnorm = GradNormBalancing(
#         group_slices = GROUP_SLICES,
#         base_weights = lw,          # preserves momentum_x x5, u_data x20, the pde_mult ramp...
#         alpha        = 0.9,         # 0.9 = smooth; lower = more reactive
#         update_every = 1000,        # every f steps
#     )
#     model_electrode.train(
#         iterations=ph['iters'], display_every=100, batch_size=2000,
#         callbacks=[*l2_trackers, resampler, gradnorm],
#         model_save_path=f"checkpoints_electrode_msffnn/electrode_{ph['tag']}"
#     )

# print("=" * 30)
# print('\n-- L-BFGS final refinement --')
# print("=" * 30)
# lw = build_weights(1.0)
# model_electrode.compile('L-BFGS', loss_weights=lw)
# losshistory, train_state = model_electrode.train(
#     batch_size=2000,
#     display_every=200,
#     callbacks=[*l2_trackers, resampler],
#     model_save_path='checkpoints_electrode_msffnn/electrode_lbfgs'
# )
# dde.saveplot(losshistory, train_state, issave=True, isplot=True)

# model testing here on 
# CHECKPOINT_PATH = "checkpoints_electrode_7_23/electrode_p3_pde_1e-1-80000.pt"
import glob 

def find_latest_checkpoint(pattern):
   
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No checkpoints found matching: {pattern}")
    
    
    def step_from_path(p):
        base = os.path.splitext(os.path.basename(p))[0]  
        parts = base.rsplit('-', 1)                        
        try:
            return int(parts[-1])
        except (ValueError, IndexError):
            return -1
    
    best = max(files, key=step_from_path)
    print(f"Found checkpoint: {best} (step {step_from_path(best)})")
    return best

CHECKPOINT_PATH = find_latest_checkpoint("checkpoints_electrode_msffnn/electrode_lbfgs-*.pt")
checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu')
if 'model_state_dict' in checkpoint:
    net_electrode.load_state_dict(checkpoint['model_state_dict'])
elif 'state_dict' in checkpoint:
    net_electrode.load_state_dict(checkpoint['state_dict'])
else:
    net_electrode.load_state_dict(checkpoint)

n_params = sum(p.numel() for p in net_electrode.parameters())
print(f"Network params: {n_params:,}")
print("Checkpoint loaded successfully!")


model_electrode.compile("L-BFGS", loss_weights=build_weights(1.0))  
model_electrode.restore(CHECKPOINT_PATH, verbose=1)
N_TEST, SEED, OUTDIR = 6000, 0, "checkpoints_electrode_msffnn"
FIELDS = [  # name, output idx, raw col in `cases`, (min, scale), unit
    ("u",0,2,(u_min_electrode,u_SCALE_electrode),"m/s"), ("v",1,3,(v_min_electrode,v_SCALE_electrode),"m/s"),
    ("p",2,4,(p_min_electrode,p_SCALE_electrode),"Pa"),  ("Y_H2O",3,5,(Y_H2O_min_electrode,Y_H2O_SCALE_electrode),"-"),
    ("T",4,6,(T_min_electrode,T_SCALE_electrode),"K"),   ("phil",5,7,(phil_min_electrode,phil_SCALE_electrode),"V"),
    ("phis",6,8,(phis_min_electrode,phis_SCALE_electrode),"V"),
]
rel_l2 = lambda pr,tr: np.linalg.norm(pr-tr)/(np.linalg.norm(tr)+1e-12)*100.0

def _plot(tag_label, Xp, Yp, results, deviation=False):
    
    Xmm, Ymm = Xp*1e3, Yp*1e3
    fig, axes = plt.subplots(len(results), 3, figsize=(15, 2.2*len(results)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for r,(name,pr,tr,unit) in enumerate(results):
        pr_show, tr_show = (pr, tr)
        if deviation:
            mu = float(tr.mean()); pr_show, tr_show = pr - mu, tr - mu   # show structure, not offset
        vmin, vmax = float(tr_show.min()), float(tr_show.max())          # SHARED scale (pred & COMSOL)
        if vmax - vmin < 1e-30: vmax = vmin + 1e-30
        err = np.abs(pr - tr)
        emax = float(np.percentile(err, 99)) or float(err.max()) or 1.0  # robust: ignore lone outliers
        rmse = float(np.sqrt(np.mean((pr - tr)**2))); mx = float(err.max())
        etitle = f"{name} |err|  relL2={rel_l2(pr,tr):.1f}%  max={mx:.2e}{unit}  rmse={rmse:.2e}{unit}"
        for c,(title,vals,cmap,lo_,hi_) in enumerate([
                (f"{name} predicted", pr_show, "viridis", vmin, vmax),
                (f"{name} COMSOL",    tr_show, "viridis", vmin, vmax),
                (etitle,              err,     "inferno", 0.0,  emax)]):
            ax=axes[r,c]; s=ax.scatter(Xmm,Ymm,c=vals,s=5,cmap=cmap,vmin=lo_,vmax=hi_)
            ax.set_title(title,fontsize=7); ax.set_aspect("auto")
            if r==len(results)-1: ax.set_xlabel("x [mm]")
            if c==0: ax.set_ylabel("y [mm]")
            fig.colorbar(s,ax=ax,shrink=0.85)
    fig.suptitle(tag_label,fontsize=12)
    plt.savefig(f"{OUTDIR}/test_{tag_label.split()[0]}_fields.png",dpi=150,bbox_inches="tight"); plt.show()
 
def test_points(samp, V_phys, label):
    xy_n = np.column_stack([nc(samp[:,0],x_min_electrode,x_SCALE_electrode),
                            nc(samp[:,1],y_min_electrode,y_SCALE_electrode),
                            np.full(len(samp), float(ncV(V_phys)))]).astype(np.float32)
    pred_n = model_electrode.predict(xy_n)
    print(f"\n── {label}  (V={V_phys}, V_n={float(ncV(V_phys)):.3f}) on {len(samp)} pts ──")
    print(f"{'field':7s}{'rel-L2 %':>10s}{'RMSE':>13s}{'max|err|':>13s}{'spread':>13s}")
    results=[]
    for name,oi,rc,(mn,sc),unit in FIELDS:
        if name in PV:
            _sv,_mv = PV[name]; _vn=float(ncV(V_phys))
            pr = pred_n[:,oi]*float(np.interp(_vn,PV_KNOTS,_sv)) + float(np.interp(_vn,PV_KNOTS,_mv))
        else:
            pr = pred_n[:,oi]*sc+mn
        tr=samp[:,rc]; err=pr-tr
        print(f"{name:7s}{rel_l2(pr,tr):>10.2f}{np.sqrt((err**2).mean()):>12.3e}{unit:1s}"
              f"{np.abs(err).max():>12.3e}{unit:1s}{tr.max()-tr.min():>12.3e}{unit:1s}")
        results.append((name,pr,tr,unit))
    _plot(label, samp[:,0], samp[:,1], results)
 

for tag in CASES:
    arr = cases[tag]                                    # [N,10] physical rows for this voltage
    idx = np.random.default_rng(SEED).choice(len(arr), min(N_TEST, len(arr)), replace=False)
    test_points(arr[idx], CASES[tag], f"{tag}")
 

TEST_VOLTAGES = [1.18, 1.22, 1.38, 1.42]   
for V_t in TEST_VOLTAGES:
    try:
        test_arr = load_case(V_t)
        test_points(test_arr, V_t, f"testV{V_t}")
    except FileNotFoundError:
        print(f"\n[skip held-out V_TEST={V_t}: "
              f"no 2D_electrode_linear_{V_t}.txt in {DATA_DIR}]")
 
# now we move to audit
print("Starting Audit of PDE Residuals on COMSOL Points...")
res_names = ["cont", "momx", "momy", "ionic", "electronic", "species", "energy"]
print("\n── PDE-residual audit (RMS per residual, on COMSOL points) ──")
for tag, V in CASES.items():
    arr = cases[tag]
    sub = arr[np.random.default_rng(1).choice(len(arr), min(4000, len(arr)), replace=False)]
    res = model_electrode.predict(to_norm_xyV(sub), operator=pde_electrode)
    if not isinstance(res, (list, tuple)):
        res = [res]
    print(f"  {tag:6s} " + " | ".join(
        f"{n}={np.sqrt((np.asarray(r)**2).mean()):.2e}" for n, r in zip(res_names, res)))

import matplotlib.pyplot as plt

IF_FIELDS = [("u", 0, 2, "m/s"), ("v", 1, 3, "m/s"), ("T", 4, 6, "K"), ("Y_H2O", 3, 5, "-")]

def plot_interface(tag):
    arr = interface[tag]                          
    arr = arr[np.argsort(arr[:, 0])]              
    Xmm = arr[:, 0] * 1e3
    V_phys = float(CASES[tag])
    pred_n = model_electrode.predict(to_norm_xyV(arr))   

    fig, axes = plt.subplots(len(IF_FIELDS), 2, figsize=(11, 2.6 * len(IF_FIELDS)),
                             constrained_layout=True)
    axes = np.atleast_2d(axes)
    for r, (name, oi, rc, unit) in enumerate(IF_FIELDS):
        if name in PV:                            # v uses per-voltage scaling
            s_vals, m_vals = PV[name]; vn = float(ncV(V_phys))
            pr = pred_n[:, oi] * float(np.interp(vn, PV_KNOTS, s_vals)) + float(np.interp(vn, PV_KNOTS, m_vals))
        else:                                     # u, T, Y_H2O: global linear scaling
            mn, sc = FIELDS[oi][3]; pr = pred_n[:, oi] * sc + mn
        tr = arr[:, rc]
        err = np.abs(pr - tr)

        # left: model & COMSOL overlaid on the same axis
        axes[r, 0].plot(Xmm, tr, color="tab:blue", lw=1.8, label="COMSOL")
        axes[r, 0].plot(Xmm, pr, color="tab:red",  lw=1.4, ls="--", label="model")
        axes[r, 0].set_title(f"{name}", fontsize=9)
        axes[r, 0].set_ylabel(f"{name} [{unit}]")
        if r == 0:
            axes[r, 0].legend(fontsize=8)

        # right: absolute error
        axes[r, 1].plot(Xmm, err, color="tab:purple")
        axes[r, 1].set_title(f"{name} |model-COMSOL|  max={err.max():.2e}{unit}  "
                             f"rmse={np.sqrt((err**2).mean()):.2e}{unit}", fontsize=8)
        axes[r, 1].set_ylabel(f"|err| [{unit}]")

        if r == len(IF_FIELDS) - 1:
            axes[r, 0].set_xlabel("x [mm]"); axes[r, 1].set_xlabel("x [mm]")
    fig.suptitle(f"Interface (y = y_min) — {tag}  (V = {V_phys})", fontsize=12)
    plt.savefig(f"{OUTDIR}/interface_{tag}.png", dpi=150, bbox_inches="tight"); plt.show()

for tag in CASES:            # low, then med, then high
    plot_interface(tag)


from scipy.interpolate import griddata
_F      = F                
_R_bv   = R_u
_R_eq   = R_u
_iexcat = iexcat
_avc    = avc
_MH2O, _MH2 = 0.018015, 0.002016

def current_flux(x, y_pred):
    Vn = x[:, 2:3].detach()
    s_phil = pv_scale_t(Vn, S_PHIL)         
    s_phis = pv_scale_t(Vn, S_PHIS)
    dphil_dy_n = dde.grad.jacobian(y_pred, x, i=5, j=1)   
    dphis_dy_n = dde.grad.jacobian(y_pred, x, i=6, j=1)  
    dphil_dy = dphil_dy_n * (s_phil / y_SCALE_electrode) 
    dphis_dy = dphis_dy_n * (s_phis / y_SCALE_electrode)
    return [-sigma_l * dphil_dy, -sigma_s * dphis_dy]    

def J_flux(edge_rows_arr, phase="ionic"):
    arr = edge_rows_arr[np.argsort(edge_rows_arr[:, 0])]   # sort along x
    out = model_electrode.predict(to_norm_xyV(arr), operator=current_flux)
    i_l_y, i_s_y = out[0].ravel(), out[1].ravel()
    x  = arr[:, 0]
    Lx = x.max() - x.min()
    flux = i_l_y if phase == "ionic" else i_s_y            
    return abs(np.trapz(flux, x) / Lx)                     

def cell_J(samp_xy, V_phys):
    xy_n = np.column_stack([nc(samp_xy[:, 0], x_min_electrode, x_SCALE_electrode),
                            nc(samp_xy[:, 1], y_min_electrode, y_SCALE_electrode),
                            np.full(len(samp_xy), float(ncV(V_phys)))]).astype(np.float32)
    f  = _denorm_fields(model_electrode.predict(xy_n), V_phys)
    iv = local_iv(f["T"], f["Y_H2O"], f["p"], f["phil"], f["phis"])   # A/m^3
    Lx = samp_xy[:, 0].max() - samp_xy[:, 0].min()                    # membrane length [m]
    return _area_integral(samp_xy[:, 0], samp_xy[:, 1], iv) / Lx      # A/m^2

def _denorm_fields(pred_n, V_phys):
    vn = float(ncV(V_phys)); out = {}
    for name, oi, rc, (mn, sc), unit in FIELDS:
        if name in PV:                                  
            s_vals, m_vals = PV[name]
            out[name] = pred_n[:, oi]*float(np.interp(vn, PV_KNOTS, s_vals)) \
                                     + float(np.interp(vn, PV_KNOTS, m_vals))
        else:                                           
            out[name] = pred_n[:, oi]*sc + mn
    return out

def local_iv(T, Y, p, phil, phis):
    T    = torch.as_tensor(T,    dtype=torch.float32).reshape(-1, 1)
    Y    = torch.as_tensor(Y,    dtype=torch.float32).reshape(-1, 1)
    p    = torch.as_tensor(p,    dtype=torch.float32).reshape(-1, 1)
    phil = torch.as_tensor(phil, dtype=torch.float32).reshape(-1, 1)
    phis = torch.as_tensor(phis, dtype=torch.float32).reshape(-1, 1)
    denom = (1 - Y)/_MH2 + Y/_MH2O
    ph2   = ((1 - Y)/_MH2)/denom * p
    ph2o  = (Y/_MH2O)/denom * p
    dH = _eval_enthalpy(H2_HIGH, T) - _eval_enthalpy(H2O_HIGH, T)
    dS = _eval_entropy(H2_HIGH, T)  - _eval_entropy(H2O_HIGH, T)
    dG = dH - T*dS
    Eeqref = (-0.5*dG/_F) - EEQ_RHE
    Eeq    = Eeqref - (_R_eq*T/(2*_F))*torch.log(ph2/ph2o)
    eta    = phis - phil - Eeq
    bv_a   = torch.clamp( calphaa*_F*eta/(_R_bv*T), -15, 15)
    bv_c   = torch.clamp(-calphac*_F*eta/(_R_bv*T), -15, 15)
    iv     = _avc * _iexcat*(torch.exp(bv_a) - torch.exp(bv_c))
    return iv.detach().cpu().numpy().ravel()            # A/m^3

def _area_integral(x, y, f, nx=400, ny=200):
    xi = np.linspace(x.min(), x.max(), nx); yi = np.linspace(y.min(), y.max(), ny)
    XI, YI = np.meshgrid(xi, yi)
    FI = np.nan_to_num(griddata((x, y), f, (XI, YI), method="linear"), nan=0.0)
    return np.trapz(np.trapz(FI, xi, axis=1), yi)
_trapz = getattr(np, "trapezoid", None) or np.trapz

def comsol_J(V):
    d = np.loadtxt(f"{DATA_DIR}/2D_electrode_linear_{V}.txt", skiprows=SKIPROWS)      
    xr, yr = np.round(d[:, 0], 10), np.round(d[:, 1], 10)
    xs, ys = np.unique(xr), np.unique(yr)
    phis = np.empty((len(ys), len(xs)))
    phis[np.searchsorted(ys, yr), np.searchsorted(xs, xr)] = d[:, 8]
    dphis_dy = (-3 * phis[0] + 4 * phis[1] - phis[2]) / (2 * (ys[1] - ys[0]))
    return -float(sigma_s) * _trapz(dphis_dy, xs) / (xs[-1] - xs[0])


geom = cases[next(iter(CASES))][:, :2]    
V_sweep = np.linspace(V_MIN, V_HI, 25)
df_comsol = pd.read_csv("750_data.csv")    
J_sweep = np.array([abs(cell_J(geom, V)) for V in V_sweep])
V_comsol = sorted(list(CASES.values()) + TEST_VOLTAGES)

# Plot the predicted curve
fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
ax.plot(df_comsol['io'] / 1e4, df_comsol['voltage'], "o", color="tab:gray", mfc="none", lw=2,
        label="experiment (COMSOL's fit target)")
ax.plot([abs(comsol_J(V)) / 1e4 for V in V_comsol], V_comsol, "s", color="black", label="COMSOL")
ax.plot(J_sweep / 1e4, V_sweep, "-", color="tab:red", lw=2, label="PINN (swept)")

ax.set_xlabel("Current density  J  [A/cm$^2$]")
ax.set_ylabel("Cell voltage  V  [V]")
ax.set_title("Polarization (I–V) curve")
ax.legend()
ax.grid(alpha=0.3)

plt.savefig(f"{OUTDIR}/polarization_curve.png", dpi=150, bbox_inches="tight")
plt.show()