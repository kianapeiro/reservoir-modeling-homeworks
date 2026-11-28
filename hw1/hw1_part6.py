import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv, yv
from scipy.optimize import brentq

# Parameters in Field Units
P_i = 3000        # Initial reservoir pressure [psi]
P_w = 1000        # Wellbore pressure [psi]
k = 100           # Permeability [mD]
phi = 0.234       # Porosity
mu = 1            # Viscosity [cp]
C_t = 15e-6       # Total compressibility [psi⁻¹]
rw = 0.328        # Wellbore radius [ft]
R = 1000          # Reservoir outer radius [ft]
t_days = [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]  # Time [days]
r_De = R / rw

def find_lambda_roots(r_De, n_roots):
    if r_De <= 1:
        raise ValueError("r_De must be greater than 1 for the approximation to be valid.")
    
    roots = []
    spacing = np.pi / (r_De - 1)  # Expected root spacing
    lambda_start = 0  # Start near zero to catch the first root
    
    def f(lam):
        return yv(0, lam) * jv(0, lam * r_De) - jv(0, lam) * yv(0, lam * r_De)
    
    for n in range(1, n_roots + 1):
        # Estimate next root based on spacing
        lambda_approx = n * spacing
        a = max(0, lambda_approx * 0.5)
        if roots:  # Use previous root as lower bound if available
            a = max(roots[-1] + 1e-10, a)
        b = lambda_approx * 2
        
        # Incremental search if initial bracket fails
        f_a = f(a)
        f_b = f(b)
        if f_a * f_b > 0:  # No sign change in initial bracket
            step = spacing / 10  # Fine step size
            b_max = lambda_approx * 10  # Reasonable upper limit
            while a < b_max:
                b = a + step
                f_b = f(b)
                if f_a * f_b < 0:  # Sign change found
                    break
                a = b
                f_a = f_b
            else:
                print(f"Warning: Root {n} not found within expanded interval [0, {b_max}].")
                continue
        try:
            root = brentq(f, a, b)
            roots.append(root)
        except ValueError:
            print(f"Warning: Root {n} not found within bracket [{a}, {b}].")
            continue
    
    return np.array(roots)

lambda_n = find_lambda_roots(r_De, 10)

# Compute coefficients c_n
Cn = []
for lam in lambda_n:
    J0_lam = jv(0, lam)
    J0_lam_rDe = jv(0, lam * r_De)
    numerator = np.pi * J0_lam_rDe**2
    denominator = J0_lam**2 - J0_lam_rDe**2
    if abs(denominator) < 1e-12:  # small threshold instead of zero
        Cn_val = 0.0
    else:
        Cn_val = numerator / denominator
    Cn.append(Cn_val)
Cn = np.array(Cn)

# Compute and plot P_D vs r_D at different t
r_D = np.linspace(1, r_De, 100)
plt.figure()

for t in t_days:
    P_D = np.zeros_like(r_D)
    tD = k * t * 0.0002637 / (mu * phi * C_t * rw**2)
    for i, rD in enumerate(r_D):
        # Steady-state term
        steady_term = 1 - np.log(rD) / np.log(r_De)
        # Transient term
        transient_sum = 0.0
        for lam, cn in zip(lambda_n, Cn):
            Y0_lam = yv(0, lam)
            J0_lam = jv(0, lam)
            J0_term = jv(0, lam * rD)
            Y0_term = yv(0, lam * rD)
            bessel_combo = Y0_lam * J0_term - J0_lam * Y0_term
            exponential = np.exp(-lam**2 * tD)
            transient_sum += cn * bessel_combo * exponential
        P_D[i] = steady_term + transient_sum
    plt.plot(r_D, P_D, label=f't = {t}')

# Plot results
plt.xlabel('Dimensionless Radius, rD')
plt.ylabel('Dimensionless Pressure, PD')
plt.title('Dimensionless Pressure Profile at Different t')
plt.grid(True)
plt.legend()
plt.show()