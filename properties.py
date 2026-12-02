# import all the libraries here
import numpy as np
import torch

# define property functions here 
def torch_polyval(coeffs, x_tensor):
    """Horner's method — fast, numerically stable, keeps autograd graph."""
    res = torch.zeros_like(x_tensor) + coeffs[0]
    for c in coeffs[1:]:
        res = res * x_tensor + c
    return res

def vectorized_binary_brokaw(T: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, mu1: torch.Tensor, mu2: torch.Tensor, MW1: float, MW2: float):
    """
    Fully vectorized Brokaw viscosity for a binary gas mixture.
    T, y1, y2, mu1, mu2 must be NumPy arrays of the exact same shape.
    MW, MD, and S are the scalar constants for the two species.
    """
    
    # 3. Mass Ratio Terms (Mij)
    M12 = MW1 / MW2
    M21 = MW2 / MW1
    M12_45 = MW1**0.45 / MW2**0.45
    M21_45 = MW2**0.45 / MW1**0.45
    
    # 4. mij Terms
    m12 = np.sqrt(np.sqrt(4.0 / ((1.0 + 1.0/M12) * (1.0 + M12))))
    m21 = np.sqrt(np.sqrt(4.0 / ((1.0 + 1.0/M21) * (1.0 + M21))))
    
    # 5. Aij Terms (A11 and A22 are 1.0)
    A12 = (m12 / np.sqrt(M12)) * (1.0 + (M12 - M12_45) / (2.0*(1.0 + M12) + (1.0 + M12_45)/(np.sqrt(m12)*(1.0 + M12))))
    A21 = (m21 / np.sqrt(M21)) * (1.0 + (M21 - M21_45) / (2.0*(1.0 + M21) + (1.0 + M21_45)/(np.sqrt(m21)*(1.0 + M21))))
    
    # 6. Phi Terms (phi11 and phi22 are 1.0)
    rt_mu1 = torch.sqrt(mu1)
    rt_mu2 = torch.sqrt(mu2)
    
    phi12 = (rt_mu1 / rt_mu2) *  A12
    phi21 = (rt_mu2 / rt_mu1) *  A21 # S21 = S12
    
    # 7. Final Double Summation (Unrolled)
    # Inner sum for Component 1 (Water)
    den1 = x1 * 1.0 + x2 * phi12
    # Inner sum for Component 2 (Hydrogen)
    den2 = x1 * phi21 + x2 * 1.0
    
    # Outer sum
    mu_mix = (x1 * mu1 / den1) + (x2 * mu2 / den2)
    
    return mu_mix


def cpmix(Yi, cpi, cpj):
    """Calculate mixture specific heat capacity (cp) given mass fraction and pure component cps."""
    return ((cpi * Yi)/0.018) + ((cpj * (1 - Yi))/0.002016)


def vectorized_thermal_conductivity(T, P, Y_H2O, mu_H2, mu_H2O, k_H2, k_H2O):
    """
    Calculates the mixture thermal conductivity of an H2/H2O gas mixture
    using the Wassiljewa equation and Lindsay-Bromley interaction parameters.
    
    All inputs must be NumPy arrays of the exact same shape (e.g., 3000 points),
    or scalars that can be broadcast across the arrays.
    
    Inputs:
    T       : Temperature array (K)
    Y_H2O   : Mass fraction array of H2O
    P       : Pressure array (Pa)
    k_H2    : Pure thermal conductivity array of H2 (W/m*K)
    k_H2O   : Pure thermal conductivity array of H2O (W/m*K)
    mu_H2   : Pure dynamic viscosity array of H2 (Pa*s)
    mu_H2O  : Pure dynamic viscosity array of H2O (Pa*s)
    """
    
    # 1. Constants
    eps = torch.finfo(float).eps # Machine epsilon to prevent division by zero
    
    # T in Kelvin, Pressure in Pascals, k in W/m/K, mu in Pa*s
    
    M_H2 = 2.01588 / 1000.0
    M_H2O = 18.01528 / 1000.0

    # Calculate mole fractions from mass fraction
    M_n = 1 / ((Y_H2O / M_H2O) + ((1 - Y_H2O) / M_H2))
    x_H2 = ((1 - Y_H2O) / M_H2) * M_n
    x_H2O = (Y_H2O / M_H2O) * M_n

    Tb_H2 = 20.4
    Tb_H2O = 373.15
    
    # Pre-calculate Sutherland constant equivalents
    S_H2 = 1.5 * Tb_H2
    S_H2O = 1.5 * Tb_H2O
    
    # Cross-collision term (using the 0.773 constant from your specific model)
    S_12 = 0.773 * np.sqrt(2.25 * Tb_H2 * Tb_H2O)
    
    # 2. Safety wrappers for mole fractions
    x1 = x_H2
    x2 = x_H2O
    
    # 3. Calculate Lindsay-Bromley Interaction Parameters (Phi_ij)
    # Phi for H2 interacting with H2O
    Phi_12 = 0.25 * (
        1.0 + torch.sqrt( (mu_H2 / mu_H2O) * (M_H2O / M_H2)**0.75 * (T + S_H2) / (T + S_H2O) )
    )**2 * (T + S_12) / (T + S_H2)
    
    # Phi for H2O interacting with H2
    Phi_21 = 0.25 * (
        1.0 + torch.sqrt( (mu_H2O / mu_H2) * (M_H2 / M_H2O)**0.75 * (T + S_H2O) / (T + S_H2) )
    )**2 * (T + S_12) / (T + S_H2O)
    
    # 4. Calculate Wassiljewa Mixture Thermal Conductivity
    term1 = (x1 * k_H2) / (x1 + x2 * Phi_12)
    term2 = (x2 * k_H2O) / (x2 + x1 * Phi_21)
    
    k_mix = term1 + term2
    
    return k_mix

def effective_diff(T : torch.Tensor, P : torch.Tensor):
    term_1 = np.sqrt((1/0.018) + (1/0.002016))
    term_2 = (6.12 ** 0.333) + (13.1 ** 0.333) 
    dbinar = (1.01325e-2 * (T ** 1.75)) * term_1 / (P * (term_2 ** 2))
    dknudh2 = (0.3e-6/3) * torch.sqrt(8 * 8.314 * T / (np.pi * 0.002016))
    dknudh2o = (0.3e-6/3) * torch.sqrt(8 * 8.314 * T / (np.pi * 0.018))
    dknud = torch.mean(torch.stack([dknudh2, dknudh2o], dim=0), dim=0)

    return (0.35/3) * (1 / ((1/dknud) + (1/dbinar)))


def binary_diff(T : torch.Tensor, P : torch.Tensor):
    term_1 = np.sqrt((1/0.018) + (1/0.002016))
    term_2 = (6.12 ** 0.333) + (13.1 ** 0.333) 
    dbinar = (1.01325e-2 * (T ** 1.75)) * term_1 / (P * (term_2 ** 2))
    return dbinar

# Getting the enthalpy and entropy of species

def _eval_enthalpy(a, T):
    """H [J/mol] from NASA coefficients and temperature array."""
    return 8.314462618 * T * (a[0] + a[1]*T/2 + a[2]*T**2/3
                    + a[3]*T**3/4 + a[4]*T**4/5 + a[5]/T)

def _eval_entropy(a, T):
    """S [J/(mol·K)] from NASA coefficients and temperature array."""
    return 8.314462618 * (a[0]*torch.log(T) + a[1]*T + a[2]*T**2/2
                + a[3]*T**3/3 + a[4]*T**4/4 + a[6])

def _cp_molar_np(a, T):
    """Cp/R polynomial → Cp [J/(mol·K)]"""
    return 8.314462618 * (a[0] + a[1]*T + a[2]*T**2 + a[3]*T**3 + a[4]*T**4)

def cp_mixture_mass_torch(T, Y_H2O, coeff_H2, coeff_H2O):
    """Mass-weighted mixture Cp [J/(kg·K)] — PyTorch tensor."""
    
    cpH2 = _cp_molar_np(coeff_H2, T) / 0.002016
    cpH2O = _cp_molar_np(coeff_H2O, T) / 0.018

    return ((Y_H2O * cpH2O) + ((1.0 - Y_H2O) * cpH2)) 

def mole_to_mass(mole_i, species=['H2', 'H2O']):
    Mavg = (0.5 * 0.018) + (0.5 * 0.00216)
    if species == 'H2':
        return mole_i * 0.00216 / Mavg
    else:
        return mole_i * 0.018 / Mavg
    
def safe_range(lo, hi):
    return float(hi - lo) if abs(hi - lo) > 1e-30 else 1.0