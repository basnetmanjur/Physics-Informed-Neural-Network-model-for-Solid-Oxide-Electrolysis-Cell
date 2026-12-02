
import matplotlib
matplotlib.use('Agg')          
import deepxde as dde
import numpy as np
import pandas as pd
import torch
import skopt 
from skopt import 
from skopt.plots import 
from skopt.space import 
from skopt.utils import 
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

os.makedirs('checkpoints_electrode_cnn', exist_ok=True)

if torch.cuda.is_available():
    device = torch.device('cuda')
    print("=" * 30)
    print(f'Using GPU: {torch.cuda.get_device_name(0)}')
    print("=" * 30)
    torch.set_default_device("cuda")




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


SKIPROWS = 1                         


DATA_DIR = "../channel_Data"         
CASES    = {"medlow" : 1.08, "med" : 1.14, "medhigh" : 1.283, "closetohigh" : 1.34,  "high": 1.4449}     
V_TEST   = [1.18, 1.38]                              
FIELD_TAG = {"u": "2Du", "v": "2Dv", "p": "2Dp", "Y": "2DY", "T": "2DT"} 
N_INTERIOR = 6000                           
 
# here we load each file one by one by the columns
# x, y, u, v, p, Y, T, phil, phis   (9 cols, 1 header row)

def load_case(voltage):
    d = np.loadtxt(f"{DATA_DIR}/2D_electrode_linear_{voltage}.txt", skiprows=SKIPROWS)
    return d.astype(np.float32)

cases = {}
for tag, V in CASES.items():
    a = load_case(V)
    Vcol = np.full((len(a), 1), np.float32(V))
    cases[tag] = np.hstack([a, Vcol])        # [N, 8] = x, y, u, v, p, Y, T, V
electrode_param = np.vstack(list(cases.values()))
print(f"loaded {len(cases)} voltages, {electrode_param.shape[0]} total points, cols=[x,y,u,v,p,Y,T,V]")

## scale variables ##
def minmax_scale_min(col):
    lo, hi = float(col.min()), float(col.max())
    rng = hi - lo
    return np.float32(rng if rng > 1e-12 else 1.0), np.float32(lo)
 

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
ncV = lambda V: (np.asarray(V, np.float32) - V_MIN) / V_SCALE     
for vt in V_TEST:
    print(f"V range [{V_MIN}, {V_HI}] -> V_test {vt} maps to V_n = {float(ncV(vt)):.3f}")

# per  voltage scaling for v, T, phil, phis (scale and min for each voltage)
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
S_PHIL, M_PHIL = per_voltage_fit(7)
S_PHIS, M_PHIS = per_voltage_fit(8)
PV = {"v": (S_V, M_V),  "phil": (S_PHIL, M_PHIL), "phis": (S_PHIS, M_PHIS)}
print(f"[per-voltage] V_n knots = {PV_KNOTS}")
print(f"  v    scale/voltage = {S_V}")
print(f"  phil scale/voltage = {S_PHIL}")
print(f"  phis scale/voltage = {S_PHIS}")

def pv_norm(x, vn, s_vals, m_vals):          # from physical to normalized (numpy)
    s = np.interp(vn, PV_KNOTS, s_vals); m = np.interp(vn, PV_KNOTS, m_vals)
    return ((x - m) / s).astype(np.float32)
def pv_denorm(xn, vn, s_vals, m_vals):       # from normalized to physical (numpy)
    s = np.interp(vn, PV_KNOTS, s_vals); m = np.interp(vn, PV_KNOTS, m_vals)
    return xn * s + m
def _interp_t(vn, xk, yk):                   # linear interpoltation 
    vn = vn.detach().clamp(min=float(xk[0]), max=float(xk[-1]))
    out = torch.full_like(vn, float(yk[0]))
    for k in range(len(xk) - 1):
        x0, x1 = float(xk[k]), float(xk[k + 1]); y0, y1 = float(yk[k]), float(yk[k + 1])
        seg = y0 + (vn - x0) / (x1 - x0) * (y1 - y0)
        out = torch.where((vn >= x0) & (vn <= x1), seg, out)
    return out
def pv_scale_t(vn, s_vals): return _interp_t(vn, PV_KNOTS, s_vals)
def pv_min_t(vn, m_vals):   return _interp_t(vn, PV_KNOTS, m_vals)



# Inlet conditions for scaling reference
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


def nc(val, vmin, vscale):                   # from physical to normalized (numpy)
    return (val - vmin) / vscale
 

def to_norm_xyV(sub):                        
    return np.column_stack([
        nc(sub[:, 0], x_min_electrode, x_SCALE_electrode),
        nc(sub[:, 1], y_min_electrode, y_SCALE_electrode),
        ncV(sub[:, 9]),
    ]).astype(np.float32)
 
# do a curve fit here for different properties 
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

# Here the scale is used to divide each PDE by a constant term which is also the most dominant term 
# This is to get O(1) for all PDEs
# on the right we have the terms that are dominant
CONT_SCALE_ELECTRODE    = np.float32(3.343)       # v_y
MOMX_SCALE_ELECTRODE    = np.float32(9057)        # Knudsen slip (= 735 N/m^3; old equation without it: 4.394e4, Darcy)
MOMY_SCALE_ELECTRODE    = np.float32(1.749e6)     # pressure p_y (old equation: 1.743e6)
CHARGE_SCALE_ELECTRODE  = np.float32(0.1670)      # G*phi_yy     (= 9.146e7 A/m^3 / IV_REF)
SPECIES_SCALE_ELECTRODE = np.float32(1.226)       # reaction     (= 6.127 kg/(m^3 s); old Fick equation: 2.054)
ENERGY_SCALE_ELECTRODE  = np.float32(2.491)       # cond T_yy    (old, divided by the local rho cp: 2.59)


x_REF = electrode_param[:, 0].max() - electrode_param[:, 0].min()  # [m]
y_REF = electrode_param[:, 1].max() - electrode_param[:, 1].min()  # [m]

u_REF = electrode_param[:, 2].max()
if abs(u_REF) < 1e-12:
    u_REF = 1.0 
v_REF = u_REF  
p_REF = rhoref * u_REF**2   

# a lot of these parameters come from COMSOL and also the terms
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
    # this is based on COMSOL since COMSOL includes the wall slip velocity in the force terms for both momentum equations
    MA, MB = M_H2O_WE2, M_H2_WE2
    dn  = (1 - w) / MB + w / MA                                       
    DWa = D_PORE * torch.sqrt(8 * R_u * T / (np.pi * MA)) / 3         
    DWb = D_PORE * torch.sqrt(8 * R_u * T / (np.pi * MB)) / 3        
    Dab = (0.0101325 * T ** 1.75 * np.sqrt(1 / 2.01588 + 1 / 18.01528)
           / (pA * (6.12 ** (1 / 3) + 13.1 ** (1 / 3)) ** 2))       
    dDW = ((1 - w) / (MB * DWb) + w / (MA * DWa)) / dn             
    den = (-w * (-1 / Dab - 1 / (DWa * dDW * DWb)) / (dn * MB) + (1 - w) / (Dab * MB * dn)
           + (1 - w / (dn * MA * DWa * dDW)) / DWa) * dDW
    c   = MA * (1 / (MA * DWa) - 1 / (MB * DWb)) / den
    dxa = 1 / (dn ** 2 * MA * MB)                                    
    kp  = w * (1 - 1 / (dDW * DWa)) / (pA * dn * MA)
    uWx = (dxa * w_x + kp * p_x) * c - p_x / (pA * dDW)              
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

    # all the PDEs are non-dimensionalized using reference scale values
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

    # just to see if keeping T, Y and p in the graph necessarily improves the training process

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

    Mn_tcs  = 1.0 / (YH2O_phys / M_H2O_TCS + (1.0 - YH2O_phys) / M_H2_TCS)
    rho_tcs = p_phys * Mn_tcs / (R_u * T_phys)                                    
    DK_H2O  = (D_PORE / 3) * torch.sqrt(8 * R_u * T_phys / (np.pi * M_H2O_TCS))
    DK_H2   = (D_PORE / 3) * torch.sqrt(8 * R_u * T_phys / (np.pi * M_H2_TCS))
    D_H2O   = FG / (1 / D_BULK + 1 / DK_H2O)                                    
    D_H2    = FG / (1 / D_BULK + 1 / DK_H2)                                    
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
    Qmass_tcs = 0.5 * iv * (M_H2O_TCS - M_H2_TCS) / F                            
    R_w1      = 0.5 * M_H2O_TCS * iv / F                                         
    rho_tcs_star = rho_tcs / rhoref
    inv_Pe_Y  = K_sp / (rhoref * u_REF * y_REF)                  
    Qs_star   = Qmass_tcs * y_REF / (rhoref * u_REF)
    Rw_star   = R_w1 * y_REF / (rhoref * u_REF * Y_REF)

    
    G_l     = sigma_l * PHI_REF / (IV_REF * y_REF ** 2)
    G_s     = sigma_s * PHI_REF / (IV_REF * y_REF ** 2)
    iv_star = iv / IV_REF

    rhocp_star = rho_phys_fluid * cp_phys_fluid / (rhoref * cpref)
    inv_Peth   = k_phys_electrode / (rhoref * cpref * u_REF * y_REF)  
    Qe_star    = Q_energy * y_REF / (rhoref * cpref * u_REF * T_REF)
   
    return {
        
        "continuity": {
            "u_x":             aspect_ratio * dustar_dxstar,
            "v_y":             dvstar_dystar,
            "mass source":    -(2 * Qmass_cont * y_REF) / (rho_phys_fluid * u_REF),
        },
        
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



RUN_TERM_AUDIT   = False    # True: print every PDE term's size on the COMSOL data before training
STOP_AFTER_AUDIT = False    # True: exit after the audit instead of training
AUDIT_CSV        = "checkpoints_electrode_cnn/pde_term_orders.csv"

# masking some values closer to the inlet and outlet boundaries since the PDE residuals are too high there
PDE_MASK = {"momentum_x": (5, 1, 8), "momentum_y": (5, 1, 8), "species": (0, 1, 0)}

def pde_keep(eq, ny, nx, edge):
    
    a, b, c = PDE_MASK.get(eq, (0, 0, 0))
    m = np.zeros((ny, nx), dtype=bool)
    m[edge + a: ny - edge - b, edge + c: nx - edge - c] = True
    return m

def _fd_d2(f, h, axis):
    """Second derivative"""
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
        hx = (ux[-1] - ux[0]) / (len(ux) - 1) / x_SCALE_electrode    
        hy = (uy[-1] - uy[0]) / (len(uy) - 1) / y_SCALE_electrode      
        out_n = {   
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



import collections
import copy
import glob
import time
import torch.nn as nn
import torch.nn.functional as tF

SMOKE         = False      # True: help from claude here
TRAIN         = True        # False: skip training and test the latest checkpoint in CKPT_DIR
COMSOL_IV_CSV = "750_data.csv"   # EXPERIMENTAL polarization curve COMSOL was fitted to ('io' [A/m^2], 'voltage' [V])
CKPT_DIR      = "checkpoints_electrode_cnn"

TEST_VOLTAGES = [1.18, 1.22, 1.38, 1.42]      # held-out COMSOL cases 
UNET_WIDTHS   = (32, 64, 128, 256)            # channels per U-Net level (3 poolings)
N_V_COLLOC    = 3          # random voltages per step with a PDE residual but no data
PDE_EDGE      = 1          # grid lines dropped on each side for the PDE loss (one-sided stencils)
N_STRIP       = 0          
LOG_EVERY     = 10         # log every 10 steps so that we can make the loss evolution plot
DISPLAY_EVERY = 100
PLOT_EVERY    = 500
TRACK_EVERY   = 1000       # per-voltage field errors
LBFGS_ITERS   = 20 if SMOKE else 5000
LBFGS_SAVE_EVERY = 500     
GRAD_CLIP      = 1.0       
GUARD_FACTOR   = 50.0
SNAPSHOT_EVERY = 100       
MAX_ROLLBACKS  = 20
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
_trapz = getattr(np, "trapezoid", None) or np.trapz

# COMSOL grids 
def load_grid(V):
    """2D_electrode_linear_{V}.txt -> (xs, ys, G[iy, ix, col]) in float64, image layout (H = y, W = x)."""
    d = np.loadtxt(f"{DATA_DIR}/2D_electrode_linear_{V}.txt", skiprows=SKIPROWS)
    xr, yr = np.round(d[:, 0], 10), np.round(d[:, 1], 10)
    xs, ys = np.unique(xr), np.unique(yr)
    assert len(xs) * len(ys) == len(d), f"V={V}: not a full regular grid"
    G = np.empty((len(ys), len(xs), d.shape[1]))
    G[np.searchsorted(ys, yr), np.searchsorted(xs, xr)] = d
    return xs, ys, G

def normalize_fields(G, vn):
    """Physical grid G[..., 2:9] -> [7, ny, nx], normalized exactly like the old training targets."""
    return np.stack([nc(G[..., 2], u_min_electrode, u_SCALE_electrode),
                     pv_norm(G[..., 3], vn, S_V, M_V),
                     nc(G[..., 4], p_min_electrode, p_SCALE_electrode),
                     nc(G[..., 5], Y_H2O_min_electrode, Y_H2O_SCALE_electrode),
                     nc(G[..., 6], T_min_electrode, T_SCALE_electrode),
                     pv_norm(G[..., 7], vn, S_PHIL, M_PHIL),
                     pv_norm(G[..., 8], vn, S_PHIS, M_PHIS)]).astype(np.float32)

def denormalize_fields(Fn, vn):
    """[7, ny, nx] normalized -> physical (numpy float64); inverse of normalize_fields."""
    Fn = np.asarray(Fn, np.float64)
    s = lambda vals: float(np.interp(vn, PV_KNOTS, vals))
    return np.stack([Fn[0] * u_SCALE_electrode + u_min_electrode,
                     Fn[1] * s(S_V) + s(M_V),
                     Fn[2] * p_SCALE_electrode + p_min_electrode,
                     Fn[3] * Y_H2O_SCALE_electrode + Y_H2O_min_electrode,
                     Fn[4] * T_SCALE_electrode + T_min_electrode,
                     Fn[5] * s(S_PHIL) + s(M_PHIL),
                     Fn[6] * s(S_PHIS) + s(M_PHIS)])

FIELD_NAMES = ["u", "v", "p", "Y_H2O", "T", "phil", "phis"]
FIELD_UNITS = ["m/s", "m/s", "Pa", "-", "K", "V", "V"]

TRAIN_V = list(CASES.values())
NV = len(TRAIN_V)
XS, YS, _ = load_grid(TRAIN_V[0])
NY, NX = len(YS), len(XS)
PHYS = {}                                        
for V in TRAIN_V + TEST_VOLTAGES:
    try:
        xs_, ys_, PHYS[V] = load_grid(V)
    except OSError:
        print(f"[cnn] no 2D_electrode_linear_{V}.txt in {DATA_DIR} -- skipping V={V}")
        continue
    assert np.allclose(xs_, XS) and np.allclose(ys_, YS), f"V={V}: grid differs from V={TRAIN_V[0]}"
print(f"[cnn] grid {NX} x {NY}; train V = {TRAIN_V}; held-out V = {[V for V in PHYS if V not in TRAIN_V]}")

VN_TRAIN = torch.tensor([float(ncV(V)) for V in TRAIN_V], dtype=torch.float32, device=DEV)
TGT = torch.tensor(np.stack([normalize_fields(PHYS[V], float(ncV(V))) for V in TRAIN_V]), device=DEV)
XN = torch.tensor(nc(XS, x_min_electrode, x_SCALE_electrode), dtype=torch.float32, device=DEV)
YN = torch.tensor(nc(YS, y_min_electrode, y_SCALE_electrode), dtype=torch.float32, device=DEV)
HX = float((XS[-1] - XS[0]) / (NX - 1) / x_SCALE_electrode)       # grid spacing in x_n
HY = float((YS[-1] - YS[0]) / (NY - 1) / y_SCALE_electrode)       # grid spacing in y_n

PHIS0 = torch.tensor([float(pv_norm(np.zeros(1), float(ncV(V)), S_PHIS, M_PHIS)[0]) for V in TRAIN_V],
                     dtype=torch.float32, device=DEV)


def _mask(rows=slice(None), cols=slice(None)):
    m = torch.zeros(NY, NX, dtype=torch.bool, device=DEV)
    m[rows, cols] = True
    return m
_trim = int(round(0.05 * (NY - 1)))                
_xm   = int(round(0.05 * (NX - 1)))                
_band = int(np.sum(YS <= YS[0] + 0.03 * (YS[-1] - YS[0]))) 
M_INLET     = _mask(slice(_trim, NY - _trim), 0)
M_OUTLET    = _mask(slice(_trim, NY - _trim), NX - 1)
M_MEMBRANE  = _mask(NY - 1, slice(None))
M_INTERFACE = _mask(0, slice(None))
M_DATA      = _mask(slice(None), slice(N_STRIP, NX - N_STRIP))
M_INTF_BAND = _mask(slice(0, _band), slice(_xm, NX - _xm))

# ── U-CNN network 
class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, padding_mode="replicate")
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, padding_mode="replicate")

    def forward(self, h):
        return tF.silu(self.c2(tF.silu(self.c1(h))))


class GridUNet(nn.Module):
   
    def __init__(self, widths=UNET_WIDTHS, n_out=7):
        super().__init__()
        self.down, cin = nn.ModuleList(), 3
        for w in widths:
            self.down.append(ConvBlock(cin, w))
            cin = w
        self.up = nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.up.append(ConvBlock(cin + w, w))
            cin = w
        self.head = nn.Conv2d(cin, n_out, 1)

    def forward(self, inp):
        skips, h = [], inp
        for i, blk in enumerate(self.down):
            h = blk(h)
            if i < len(self.down) - 1:
                skips.append(h)
                h = tF.avg_pool2d(h, 2, ceil_mode=True)
        for blk, s in zip(self.up, reversed(skips)):
            h = tF.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)
            h = blk(torch.cat([h, s], 1))
        out = self.head(h)
        return torch.cat([out[:, :3], torch.sigmoid(out[:, 3:4]), out[:, 4:]], 1)


_IN_X = (2 * XN - 1).view(1, 1, 1, NX).expand(1, 1, NY, NX)
_IN_Y = (2 * YN - 1).view(1, 1, NY, 1).expand(1, 1, NY, NX)

def grid_input(vn):
   
    B = vn.shape[0]
    return torch.cat([_IN_X.expand(B, 1, NY, NX), _IN_Y.expand(B, 1, NY, NX),
                      (2 * vn - 1).view(B, 1, 1, 1).expand(B, 1, NY, NX)], 1)


def _d1(f, h, dim):
   
    f = f.movedim(dim, -1)
    lo  = (-3 * f[..., 0:1] + 4 * f[..., 1:2] - f[..., 2:3]) / (2 * h)
    mid = (f[..., 2:] - f[..., :-2]) / (2 * h)
    hi  = (3 * f[..., -1:] - 4 * f[..., -2:-1] + f[..., -3:-2]) / (2 * h)
    return torch.cat([lo, mid, hi], -1).movedim(-1, dim)

def _d2(f, h, dim):
    
    f = f.movedim(dim, -1)
    lo  = (2 * f[..., 0:1] - 5 * f[..., 1:2] + 4 * f[..., 2:3] - f[..., 3:4]) / h ** 2
    mid = (f[..., 2:] - 2 * f[..., 1:-1] + f[..., :-2]) / h ** 2
    hi  = (2 * f[..., -1:] - 5 * f[..., -2:-1] + 4 * f[..., -3:-2] - f[..., -4:-3]) / h ** 2
    return torch.cat([lo, mid, hi], -1).movedim(-1, dim)

def fd_derivs(Fn):
    
    dn = {}
    for c, name in enumerate(["u", "v", "p", "Y", "T", "phil", "phis"]):
        f = Fn[:, c]
        f_x = _d1(f, HX, -1)
        dn[name + "_x"]  = f_x
        dn[name + "_y"]  = _d1(f, HY, -2)
        dn[name + "_xx"] = _d2(f, HX, -1)
        dn[name + "_yy"] = _d2(f, HY, -2)
        dn[name + "_xy"] = _d1(f_x, HY, -2)
    return dn

EQ_ORDER = ["continuity", "momentum_x", "momentum_y", "ionic", "electronic", "species", "energy"]
EQ_SHORT = ["cont", "momx", "momy", "ionic", "electronic", "species", "energy"]
EQ_SCALE = [CONT_SCALE_ELECTRODE, MOMX_SCALE_ELECTRODE, MOMY_SCALE_ELECTRODE, CHARGE_SCALE_ELECTRODE,
            CHARGE_SCALE_ELECTRODE, SPECIES_SCALE_ELECTRODE, ENERGY_SCALE_ELECTRODE]
_XN_GRID = XN.view(1, 1, NX).expand(1, NY, NX)
_YN_GRID = YN.view(1, NY, 1).expand(1, NY, NX)

_KEEP = {eq: torch.tensor(pde_keep(eq, NY, NX, PDE_EDGE)[PDE_EDGE:NY - PDE_EDGE, PDE_EDGE:NX - PDE_EDGE].reshape(-1),
                          dtype=torch.float32, device=DEV) for eq in EQ_ORDER}

def pde_residuals(Fn, vn):
    
    B, e = Fn.shape[0], PDE_EDGE
    dn = fd_derivs(Fn)
    col = lambda a: a[:, e:NY - e, e:NX - e].reshape(-1, 1)
    x_in = torch.cat([col(_XN_GRID.expand(B, NY, NX)), col(_YN_GRID.expand(B, NY, NX)),
                      col(vn.view(B, 1, 1).expand(B, NY, NX))], 1)
    y_in = torch.cat([col(Fn[:, c]) for c in range(7)], 1)
    terms = electrode_terms(x_in, y_in, {k: col(d) for k, d in dn.items()})
    return [sum(terms[eq].values()) * _KEEP[eq].repeat(B).view(-1, 1) / float(sc)
            for eq, sc in zip(EQ_ORDER, EQ_SCALE)]

# ── losses
def _mse(pred, tgt, mask):
    return torch.mean((pred[:, mask] - tgt[:, mask]) ** 2)

def compute_losses(vn_colloc):
    """24 UNWEIGHTED losses: 7 PDE , 8 physics BC , 9 data."""
    vn = torch.cat([VN_TRAIN, vn_colloc])
    Fn = net(grid_input(vn))
    res = pde_residuals(Fn, vn)
    P = Fn[:NV]                                 
    u, v, phil, phis = P[:, 0], P[:, 1], P[:, 5], P[:, 6]
    Tu, Tv, Tphil = TGT[:, 0], TGT[:, 1], TGT[:, 5]
    pde  = [torch.mean(r ** 2) for r in res]
    phys = [_mse(u, Tu, M_INLET), _mse(u, Tu, M_OUTLET), _mse(u, Tu, M_MEMBRANE),
            _mse(v, Tv, M_INLET), _mse(v, Tv, M_OUTLET), _mse(v, Tv, M_MEMBRANE),
            _mse(phil, Tphil, M_MEMBRANE),
            torch.mean((phis[:, M_INTERFACE] - PHIS0[:, None]) ** 2)]
    data = [_mse(P[:, c], TGT[:, c], M_DATA) for c in range(7)] + \
           [_mse(u, Tu, M_INTF_BAND), _mse(v, Tv, M_INTF_BAND)]
    return torch.stack(pde + phys + data)


PDE_W_BASE  = [1.0, 1.0, 2.0, 5.0, 1.0, 1.0, 0.01]   # cont, mom-x, mom-y, ionic, electronic, species, energy
LOSS_TARGET = 1e-5   
with torch.no_grad():
    PDE_FLOOR = [float(torch.mean(r ** 2)) for r in pde_residuals(TGT, VN_TRAIN)]
PDE_W = [min(b, LOSS_TARGET / max(f, 1e-30)) for b, f in zip(PDE_W_BASE, PDE_FLOOR)]
print("[pde weights] " + "  ".join(f"{n}: floor={f:.2e} w={w:.3g} (base {b:g})"
                                    for n, f, w, b in zip(EQ_SHORT, PDE_FLOOR, PDE_W, PDE_W_BASE)))

def pde_w(mult):
    
    return [mult * w for w in PDE_W]

def physics_bc_weights():
    return [
        5.0,   # u_inlet
        5.0,   # u_outlet
        10.0,  # u_membrane
        5.0,   # v_inlet
        5.0,   # v_outlet
        10.0,  # v_membrane
        1.0,   # phil_membrane
        1.0,   # phis_interface (= 0 V)
    ]

def comsol_bc_weights():
    return [
        3.0,   # u_data
        1.0,   # v_data
        1.0,   # p_data
        1.0,   # Y_data
        1.0,   # T_data
        1.0,   # phil_data
        1.0,   # phis_data
        5.0,   # u_interface band
        3.0,   # v_interface band
    ]

def build_weights(pde_mult):
    return pde_w(pde_mult) + physics_bc_weights() + comsol_bc_weights()

curriculum = [
    # Phase 0: data-only warm-up
    dict(tag='p0_warmup',  pde_mult=1e-3, lr=1e-3, iters=15000),
    # Gentler ramp: 3-5x per step, NOT 10x
    dict(tag='p1_ramp',    pde_mult=5e-3, lr=1e-3, iters=15000),
    dict(tag='p2_ramp',    pde_mult=2e-2, lr=5e-4, iters=20000),
    dict(tag='p3_ramp',    pde_mult=1e-1, lr=5e-4, iters=25000),
    dict(tag='p4_ramp',    pde_mult=5e-1, lr=2e-4, iters=25000),
    dict(tag='p5_full',    pde_mult=1.0,  lr=1e-4, iters=30000),
    # Cooldown: lr decay at fixed pde_mult to settle
    dict(tag='p6_settle',  pde_mult=1.0,  lr=2e-5, iters=20000),
]

# ── monitoring ──────────────────────────────────────────────────────────────────
class LossLog:
    
    PDE_NAMES  = ["Continuity", "Mom-X", "Mom-Y", "Ionic", "Elec", "Species", "Energy"]
    DATA_NAMES = ["u", "v", "p", "Y", "T", "phil", "phis", "u (interface)", "v (interface)"]
    PDE_IDX    = list(range(0, 7))
    DATA_IDX   = list(range(15, 24))

    def __init__(self):
        self.steps, self.losses, self.totals = [], [], []
        self.h_steps, self.h_losses, self.h_totals, self.h_phase = [], [], [], []

    def add(self, step, L, total):
        self.steps.append(step)
        self.losses.append(np.asarray(L, dtype=float))
        self.totals.append(float(total))

    def record(self, step, L, total, phase):
        self.h_steps.append(step)
        self.h_losses.append(np.asarray(L, dtype=float))
        self.h_totals.append(float(total))
        self.h_phase.append(phase)

    def save_history(self, path):
        
        if not self.h_steps:
            return
        tags = [c["tag"] for c in curriculum] + ["lbfgs"]
        W = np.array([build_weights(c["pde_mult"]) for c in curriculum] + [build_weights(0.1)])
        L, ph = np.array(self.h_losses), np.array(self.h_phase)
        wL = L * W[ph]
        try:
            np.savez(path, steps=np.array(self.h_steps), phase=ph, phase_tags=np.array(tags), weights=W,
                     losses=L, pde=wL[:, :7].sum(1), bc=wL[:, 7:15].sum(1), data=wL[:, 15:].sum(1),
                     total=np.array(self.h_totals))
        except OSError as e:
            print(f"[log] could not write {path}: {e}")

    def plot(self, path, dpi=120):
        if len(self.losses) < 2:
            return
        loss, steps, total = np.array(self.losses), np.array(self.steps), np.array(self.totals)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
        for ax, idxs, names, title in [(ax1, self.PDE_IDX, self.PDE_NAMES, "PDE residuals"),
                                       (ax2, self.DATA_IDX, self.DATA_NAMES, "COMSOL data losses")]:
            for i, name in zip(idxs, names):
                ax.semilogy(steps, loss[:, i], label=name, lw=1)
            ax.set_xlabel("Step"); ax.set_ylabel("Loss (unweighted)")
            ax.set_title(f"{title} (step {steps[-1]})")
            ax.grid(alpha=0.3)
            axt = ax.twinx()                       # secondary y-axis: weighted total
            ax.set_zorder(axt.get_zorder() + 1); ax.patch.set_visible(False)   # total drawn behind
            axt.semilogy(steps, total, color="black", lw=1.6, label="Total loss")
            axt.set_ylabel("Total loss")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = axt.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=2)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

@torch.no_grad()
def predict(vn_list):
   
    vn = torch.tensor(vn_list, dtype=torch.float32, device=DEV)
    return net(grid_input(vn)).cpu().numpy()

def print_field_errors(step):
    
    Vs = list(PHYS)
    pred = predict([float(ncV(V)) for V in Vs])
    print(f"   [step {step}] field RMSE as % of its COMSOL spread at that voltage   (* = held out)")
    print("   " + f"{'V':>8s}" + "".join(f"{n:>8s}" for n in FIELD_NAMES))
    for k, V in enumerate(Vs):
        P = denormalize_fields(pred[k], float(ncV(V)))
        T = PHYS[V][..., 2:9].transpose(2, 0, 1)
        row = [100 * np.sqrt(np.mean((P[c] - T[c]) ** 2)) / max(T[c].max() - T[c].min(), 1e-30)
               for c in range(7)]
        print("   " + f"{V:>7}{' ' if V in TRAIN_V else '*'}" + "".join(f"{r:>8.2f}" for r in row))

def save_ckpt(tag, step):
    path = f"{CKPT_DIR}/cnn_{tag}-{step}.pt"
    torch.save({"state_dict": net.state_dict(), "step": step, "widths": UNET_WIDTHS}, path)
    return path

# ── training 
net = GridUNet(UNET_WIDTHS).to(DEV)
print("=" * 30)
print(f"CNN params: {sum(p.numel() for p in net.parameters()):,}")
print("=" * 30)
log = LossLog()

if TRAIN:
    opt = torch.optim.Adam(net.parameters(), lr=curriculum[0]["lr"])
    step, lr_mult, n_rollback = 0, 1.0, 0
    good = (copy.deepcopy(net.state_dict()), copy.deepcopy(opt.state_dict()), 0)   
    for i_ph, ph in enumerate(curriculum):
        iters = 30 if SMOKE else ph["iters"]
        w = torch.tensor(build_weights(ph["pde_mult"]), dtype=torch.float32, device=DEV)
        for g in opt.param_groups:
            g["lr"] = ph["lr"] * lr_mult
        print(f"\n{'=' * 50}\nPhase {ph['tag']}: pde_mult={ph['pde_mult']}, lr={ph['lr'] * lr_mult:g}, iters={iters}\n{'=' * 50}")
        recent = collections.deque(maxlen=200)    
        t0, it = time.time(), 0
        while it < iters:
            L = compute_losses(torch.rand(N_V_COLLOC, device=DEV))
            loss = (w * L).sum()
            lv = loss.item()
            med = float(np.median(recent)) if len(recent) >= 20 else None
            bad = (not np.isfinite(lv)) or (med is not None and lv > GUARD_FACTOR * med)
            if not bad:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
                bad = not torch.isfinite(gnorm)
            if bad:
                n_rollback += 1
                if n_rollback > MAX_ROLLBACKS:
                    raise RuntimeError(f"diverged {n_rollback} times; last losses {L.detach().cpu().numpy()}")
                lr_mult *= 0.5
                net.load_state_dict(good[0])
                opt.load_state_dict(good[1])
                for g in opt.param_groups:
                    g["lr"] = ph["lr"] * lr_mult
                med_txt = f"{med:.3e}" if med is not None else "n/a"
                print(f"[guard] step {step}: weighted loss {lv:.3e} (recent median {med_txt}) -> back to "
                      f"the weights of step {good[2]}, lr now {ph['lr'] * lr_mult:g} (rollback {n_rollback})")
                recent.clear()
                continue
            opt.step()
            step += 1
            it += 1
            recent.append(lv)
            Lc = L.detach().cpu().numpy()
            log.record(step, Lc, lv, i_ph)            # every step -> loss_history.npz
            if step % SNAPSHOT_EVERY == 0 and (med is None or lv < 3.0 * med):
                good = (copy.deepcopy(net.state_dict()), copy.deepcopy(opt.state_dict()), step)
            if step % LOG_EVERY == 0:
                log.add(step, Lc, lv)
            if step % DISPLAY_EVERY == 0:
                Ln = L.detach().cpu().numpy()
                print(f"step {step:7d}  weighted total {loss.item():.3e} | PDE "
                      + " ".join(f"{v:.2e}" for v in Ln[:7]) + " | data "
                      + " ".join(f"{v:.2e}" for v in Ln[15:]))
            if step % PLOT_EVERY == 0:
                log.plot(f"{CKPT_DIR}/loss_live.png")
            if step % TRACK_EVERY == 0:
                print_field_errors(step)
        print(f"phase {ph['tag']} took {time.time() - t0:.0f} s")
        save_ckpt(ph["tag"], step)
        log.plot(f"{CKPT_DIR}/loss_{ph['tag']}.png", dpi=150)
        log.save_history(f"{CKPT_DIR}/loss_history.npz")


    w = torch.tensor(build_weights(0.1), dtype=torch.float32, device=DEV)
    vn_fixed = torch.linspace(0, 1, N_V_COLLOC + 2, device=DEV)[1:-1]
    chunk = min(100, LBFGS_ITERS)
    lbfgs = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=chunk, history_size=100,
                              tolerance_grad=1e-12, tolerance_change=0.0, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad(set_to_none=True)
        L = compute_losses(vn_fixed)
        loss = (w * L).sum()
        loss.backward()
        closure.L = L.detach()
        return loss

    print(f"\n{'=' * 50}\nL-BFGS: pde_mult=0.1, up to {LBFGS_ITERS} iterations\n{'=' * 50}")
    t0, done = time.time(), 0
    next_save, partial = LBFGS_SAVE_EVERY, None
    while done < LBFGS_ITERS:
        snap = copy.deepcopy(net.state_dict())
        loss = lbfgs.step(closure)
        n_iter = lbfgs.state[lbfgs._params[0]]["n_iter"]
        if not torch.isfinite(loss) or not all(torch.isfinite(p).all() for p in net.parameters()):
            net.load_state_dict(snap)
            print(f"L-BFGS went non-finite near iteration {n_iter}: kept the weights from iteration {done} and stopped")
            break
        if n_iter == done:
            print(f"L-BFGS converged at iteration {n_iter} (loss {loss.item():.3e})")
            break
        step += n_iter - done
        done = n_iter
        Ln = closure.L.cpu().numpy()
        Ltot = float((w * closure.L).sum())        
        log.add(step, Ln, Ltot)                    
        log.record(step, Ln, Ltot, len(curriculum))
        print(f"L-BFGS {done:6d}  weighted total {loss.item():.3e} | PDE "
              + " ".join(f"{v:.2e}" for v in Ln[:7]) + " | data "
              + " ".join(f"{v:.2e}" for v in Ln[15:]))
        log.plot(f"{CKPT_DIR}/loss_live.png")
        if done >= next_save:                     
            new_partial = save_ckpt("lbfgs_partial", step)
            if partial and partial != new_partial and os.path.exists(partial):
                os.remove(partial)
            partial, next_save = new_partial, next_save + LBFGS_SAVE_EVERY
    print(f"L-BFGS took {time.time() - t0:.0f} s")
    save_ckpt("lbfgs", step)
    if partial and os.path.exists(partial):
        os.remove(partial)
    log.plot(f"{CKPT_DIR}/loss_lbfgs.png", dpi=150)
    log.save_history(f"{CKPT_DIR}/loss_history.npz")
    print_field_errors(step)
else:
    ckpts = sorted(glob.glob(f"{CKPT_DIR}/cnn_*.pt"), key=os.path.getmtime)
    assert ckpts, f"TRAIN = False but there is no checkpoint in {CKPT_DIR}"
    state = torch.load(ckpts[-1], map_location=DEV)
    net.load_state_dict(state["state_dict"])
    print(f"Loaded {ckpts[-1]} (step {state['step']})")

# testing
OUTDIR = CKPT_DIR
rel_l2 = lambda pr, tr: np.linalg.norm(pr - tr) / (np.linalg.norm(tr) + 1e-12) * 100.0
XX, YY = np.meshgrid(XS, YS)                       # [ny, nx], physical [m]

def _plot(tag_label, Xp, Yp, results, deviation=False):

    Xmm, Ymm = Xp*1e3, Yp*1e3
    fig, axes = plt.subplots(len(results), 3, figsize=(15, 2.2*len(results)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for r,(name,pr,tr,unit) in enumerate(results):
        pr_show, tr_show = (pr, tr)
        if deviation:
            mu = float(tr.mean()); pr_show, tr_show = pr - mu, tr - mu   
        vmin, vmax = float(tr_show.min()), float(tr_show.max())       
        if vmax - vmin < 1e-30: vmax = vmin + 1e-30
        err = np.abs(pr - tr)
        emax = float(np.percentile(err, 99)) or float(err.max()) or 1.0  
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
    plt.savefig(f"{OUTDIR}/test_{tag_label.split()[0]}_fields.png",dpi=150,bbox_inches="tight")
    plt.close(fig)

def test_fields(V, label):
    vn = float(ncV(V))
    P = denormalize_fields(predict([vn])[0], vn)
    Tr = PHYS[V][..., 2:9].transpose(2, 0, 1)
    print(f"\n-- {label}  (V={V}, V_n={vn:.3f}) on {NX * NY} grid pts --")
    print(f"{'field':7s}{'rel-L2 %':>10s}{'RMSE':>13s}{'max|err|':>13s}{'spread':>13s}")
    results = []
    for c, (name, unit) in enumerate(zip(FIELD_NAMES, FIELD_UNITS)):
        pr, tr = P[c].ravel(), Tr[c].ravel()
        err = pr - tr
        print(f"{name:7s}{rel_l2(pr,tr):>10.2f}{np.sqrt((err**2).mean()):>12.3e}{unit:1s}"
              f"{np.abs(err).max():>12.3e}{unit:1s}{tr.max()-tr.min():>12.3e}{unit:1s}")
        results.append((name, pr, tr, unit))
    _plot(label, XX.ravel(), YY.ravel(), results)

for tag, V in CASES.items():
    test_fields(V, tag)
for V in TEST_VOLTAGES:
    if V in PHYS:
        test_fields(V, f"testV{V}")

# PDE residuals of the prediction next to those of the COMSOL fields themselves (the floor)
print("\n-- PDE residuals (RMS of residual / *_SCALE, i.e. sqrt of the unweighted PDE loss) --")
with torch.no_grad():
    Vs = list(PHYS)
    vn = torch.tensor([float(ncV(V)) for V in Vs], dtype=torch.float32, device=DEV)
    res_pred = pde_residuals(net(grid_input(vn)), vn)
    F_comsol = torch.tensor(np.stack([normalize_fields(PHYS[V], float(ncV(V))) for V in Vs]), device=DEV)
    res_data = pde_residuals(F_comsol, vn)
npts = (NY - 2 * PDE_EDGE) * (NX - 2 * PDE_EDGE)
for k, V in enumerate(Vs):
    for lab, res in [("CNN   ", res_pred), ("COMSOL", res_data)]:
        line = " | ".join(f"{n}={torch.sqrt(torch.mean(r[k*npts:(k+1)*npts][_KEEP[eq] > 0] ** 2)).item():.2e}"
                          for n, eq, r in zip(EQ_SHORT, EQ_ORDER, res))
        print(f"  V={V:<7}{' ' if V in TRAIN_V else '*'} {lab} {line}")

# interface fields
IF_FIELDS = [("u", 0, "m/s"), ("v", 1, "m/s"), ("T", 4, "K"), ("Y_H2O", 3, "-")]

def plot_interface(V, label):
    vn = float(ncV(V))
    P = denormalize_fields(predict([vn])[0], vn)
    Tr = PHYS[V][..., 2:9].transpose(2, 0, 1)
    Xmm = XS * 1e3
    fig, axes = plt.subplots(len(IF_FIELDS), 2, figsize=(11, 2.6 * len(IF_FIELDS)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for r, (name, c, unit) in enumerate(IF_FIELDS):
        pr, tr = P[c, 0], Tr[c, 0]
        err = np.abs(pr - tr)
        axes[r, 0].plot(Xmm, tr, color="tab:blue", lw=1.8, label="COMSOL")
        axes[r, 0].plot(Xmm, pr, color="tab:red", lw=1.4, ls="--", label="CNN")
        axes[r, 0].set_title(f"{name}", fontsize=9)
        axes[r, 0].set_ylabel(f"{name} [{unit}]")
        if r == 0:
            axes[r, 0].legend(fontsize=8)
        axes[r, 1].plot(Xmm, err, color="tab:purple")
        axes[r, 1].set_title(f"{name} |CNN-COMSOL|  max={err.max():.2e}{unit}  "
                             f"rmse={np.sqrt((err**2).mean()):.2e}{unit}", fontsize=8)
        axes[r, 1].set_ylabel(f"|err| [{unit}]")
        if r == len(IF_FIELDS) - 1:
            axes[r, 0].set_xlabel("x [mm]"); axes[r, 1].set_xlabel("x [mm]")
    fig.suptitle(f"Interface (y = y_min) -- {label}  (V = {V})", fontsize=12)
    plt.savefig(f"{OUTDIR}/interface_{label}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

for tag, V in CASES.items():
    plot_interface(V, tag)


_F      = F                
_R_bv   = R_u
_R_eq   = R_u
_iexcat = iexcat
_avc    = avc
_MH2O, _MH2 = 0.018015, 0.002016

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

def cell_J(V):
    
    vn = float(ncV(V))
    P = denormalize_fields(predict([vn])[0], vn)
    iv = local_iv(P[4].ravel(), P[3].ravel(), P[2].ravel(), P[5].ravel(), P[6].ravel()).reshape(NY, NX)
    return _trapz(_trapz(iv, XS, axis=1), YS) / (XS[-1] - XS[0])

def boundary_J(phis):

    dphis_dy = (-3 * phis[0] + 4 * phis[1] - phis[2]) / (2 * (YS[1] - YS[0]))
    return -float(sigma_s) * _trapz(dphis_dy, XS) / (XS[-1] - XS[0])

def comsol_J(V):
    return boundary_J(PHYS[V][..., 8])

V_sweep = np.linspace(V_MIN, V_HI, 25)
J_sweep = np.array([abs(cell_J(V)) for V in V_sweep])

fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
if os.path.exists(COMSOL_IV_CSV):
    df_comsol = pd.read_csv(COMSOL_IV_CSV)
    ax.plot(df_comsol['io'] / 1e4, df_comsol['voltage'], "o", color="tab:gray", mfc="none", lw=2,
            label="experiment (COMSOL's fit target)")
else:
    print(f"[cnn] {COMSOL_IV_CSV} not found in {os.getcwd()} -- plotting COMSOL and the CNN only")
V_comsol = sorted(PHYS)
ax.plot([abs(comsol_J(V)) / 1e4 for V in V_comsol], V_comsol, "s", color="black", label="COMSOL")
ax.plot(J_sweep / 1e4, V_sweep, "-", color="tab:red", lw=2, label="CNN (swept)")
ax.set_xlabel("Current density  J  [A/cm$^2$]")
ax.set_ylabel("Cell voltage  V  [V]")
ax.set_title("Polarization (I–V) curve")
ax.legend()
ax.grid(alpha=0.3)
plt.savefig(f"{OUTDIR}/polarization_curve.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\n[cnn] done -- plots and checkpoints in {CKPT_DIR}/")
