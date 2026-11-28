import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import linalg
from matplotlib.animation import FuncAnimation

# Base reservoir parameters
params = {
    'pi': 1000,    # Initial pressure (psi)
    'pe': 1200,    # External boundary pressure (psi)
    'pwf': 1500,   # Well flowing pressure (psi)
    'rw': 0.5,     # Well radius (ft)
    'deltax': 100, # Grid block size in x-direction (ft)
    'deltay': 100, # Grid block size in y-direction (ft)
    'deltaz': 100, # Grid block size in z-direction (ft)
    'deltat': 0.01,# Time step (days)
    'B': 1,        # Formation volume factor
    'c': 5e-6,     # Compressibility (1/psi)
    'k': 100,      # Permeability (md)
    'phi': 0.18,   # Porosity
    'mu': 1,       # Viscosity (cp)
    'q': -1000,    # Well rate (STB/day, negative for production)
    's': -0.75,    # Skin factor
    'alfac': 5.615,# Volume conversion factor
    'Betac': 1.127,# Transmissibility conversion factor
    'vb': 1e6,     # Block volume (ft^3)
    'A': 10000,    # Cross-sectional area (ft^2)
}

# Grid and time setup
number_block = 9
times = np.arange(0, 180.01, params['deltat'])

# Compute transmissibility (T) and storage coefficient (S)
def compute_coefficients(params):
    T = params['Betac'] * params['k'] * 1e-3 * params['A'] / (params['mu'] * params['B'] * params['deltax'])
    S = (params['vb'] * params['phi'] * params['c']) / (params['alfac'] * params['B'] * params['deltat'])
    J9 = (2 * np.pi * params['k'] * params['deltaz']) / (params['mu'] * params['B'] * (np.log((0.2 * params['deltax']) / params['rw']) + params['s']))
    return T, S, J9

# Set up the coefficient matrix for a 3x3 grid
def setup_matrix(T, S, J9):
    matrix = np.zeros((number_block, number_block))
    matrix[0, 0] = -(S + 2*T); matrix[0, 1] = T; matrix[0, 3] = T
    matrix[1, 1] = -(S + 3*T); matrix[1, 0] = T; matrix[1, 2] = T; matrix[1, 4] = T
    matrix[2, 2] = -(S + 4*T); matrix[2, 1] = T; matrix[2, 5] = T
    matrix[3, 3] = -(S + 3*T); matrix[3, 0] = T; matrix[3, 4] = T; matrix[3, 6] = T
    matrix[4, 4] = -(S + 4*T); matrix[4, 1] = T; matrix[4, 3] = T; matrix[4, 5] = T; matrix[4, 7] = T
    matrix[5, 5] = -(S + 5*T); matrix[5, 2] = T; matrix[5, 4] = T; matrix[5, 8] = T
    matrix[6, 6] = -(S + 2*T); matrix[6, 3] = T; matrix[6, 7] = T
    matrix[7, 7] = -(S + 3*T); matrix[7, 4] = T; matrix[7, 6] = T; matrix[7, 8] = T
    matrix[8, 8] = -(S + 4*T + J9); matrix[8, 5] = T; matrix[8, 7] = T
    return matrix

def run_simulation(params):
    T, S, J9 = compute_coefficients(params)
    matrix = setup_matrix(T, S, J9)
    lu, piv = linalg.lu_factor(matrix)  # LU factorization for efficiency
    matrix2 = np.zeros((len(times), number_block))
    matrix2[0, :] = params['pi']
    
    # Time-stepping loop
    for j in range(1, len(times)):
        p_prev = matrix2[j-1, :]
        matrix3 = -S * p_prev
        # Apply boundary and well conditions
        matrix3[2] -= 2 * T * params['pe']
        matrix3[5] -= 2 * T * params['pe']
        matrix3[8] -= 2 * T * params['pe'] + J9 * params['pwf']
        matrix3[4] = S * p_prev[4] - params['q']
        matrix2[j, :] = linalg.lu_solve((lu, piv), matrix3)
    
    return matrix2

# Run base simulation 
matrixx_base = run_simulation(params)

# Generate 20 exponentially spaced time steps for static plot
log_times_20 = np.logspace(np.log10(params['deltat']), np.log10(times[-1]), num=20)
time_indices_20 = [np.argmin(np.abs(times - t)) for t in log_times_20]

# Plot pressure vs. grid numbers for 20 time steps
plt.figure(figsize=(12, 7))
for idx in time_indices_20:
    plt.plot(np.arange(1, number_block+1), matrixx_base[idx, :], marker='o', label=f't={times[idx]:.2f} days')
plt.xlabel('Grid Block Number')
plt.ylabel('Pressure (psi)')
plt.title('Pressure vs Grid Block Number for 20 Exponentially Spaced Times')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
plt.grid(True)
plt.tight_layout()
plt.savefig('pressure_vs_grid_numbers_log.png')
plt.close()

# Base case animation
num_frames = 100
log_times = np.logspace(np.log10(params['deltat']), np.log10(times[-1]), num=num_frames)
frame_indices = [np.argmin(np.abs(times - t)) for t in log_times]

fig, ax = plt.subplots(figsize=(20, 12))
ax.set_xlabel('Grid Block Number')
ax.set_ylabel('Pressure (psi)')
ax.set_title('Pressure vs Grid Block Number Over Time')
ax.grid(True)
p_min = matrixx_base.min()
p_max = matrixx_base.max()
ax.set_ylim([p_min - 50, p_max + 50])
ax.set_xlim([1, number_block])

fade_steps = 10
colors = plt.cm.viridis(np.linspace(0, 1, fade_steps))
lines = [ax.plot([], [], marker='o', color=colors[i], alpha=1.0)[0] for i in range(fade_steps)]

def init():
    for line in lines:
        line.set_data([], [])
        line.set_alpha(1.0)
    return lines

def update(frame):
    for i in range(fade_steps):
        prev_frame = frame - i
        if prev_frame >= 0:
            idx = frame_indices[prev_frame]
            lines[i].set_data(np.arange(1, number_block + 1), matrixx_base[idx, :])
            lines[i].set_alpha(1.0 - (i / fade_steps))
        else:
            lines[i].set_data([], [])
            lines[i].set_alpha(0.0)
    ax.set_title(f'Pressure vs Grid Block at t={times[frame_indices[frame]]:.2f} days')
    return lines

# Create animation
ani = FuncAnimation(fig, update, frames=num_frames, interval=100, blit=True, init_func=init)
ani.save('pressure_vs_grid_time_lapse.mp4', writer='ffmpeg', dpi=200)
plt.close()

# Function to plot sensitivity analysis for a parameter
def plot_sensitivity_grids_param(results, param_name, unit):
    param_values = list(results.keys())
    log_times_6 = np.logspace(np.log10(params['deltat']), np.log10(times[-1]), num=6)
    time_indices = [np.argmin(np.abs(times - t)) for t in log_times_6]
    all_pressures = np.concatenate([results[val][time_indices, :] for val in param_values])
    p_min = all_pressures.min()
    p_max = all_pressures.max()
    fig, axes = plt.subplots(len(param_values), len(time_indices), figsize=(18, 24), sharex=True, sharey=True)
    for i, val in enumerate(param_values):
        for j, idx in enumerate(time_indices):
            ax = axes[i, j]
            p_grid = results[val][idx, :].reshape(3, 3)
            im = ax.imshow(p_grid, cmap='jet', origin='lower', vmin=p_min, vmax=p_max)
            ax.axis('off')
            if i == 0:
                ax.set_title(f't={times[idx]:.2f} days', fontsize=10)
        axes[i, 0].text(-0.3, 0.5, f'{param_name}={val:.3f} {unit}', transform=axes[i, 0].transAxes,
                        fontsize=10, va='center', ha='right')
    
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Pressure (psi)', fontsize=12)
    
    plt.suptitle(f'Pressure Distribution Sensitivity for {param_name}', fontsize=16, y=0.95)
    plt.savefig(f'pressure_distribution_sensitivity_{param_name}.png', bbox_inches='tight')
    plt.close()

# Function to animate sensitivity analysis
def animate_sensitivity_multi(results, param_name, unit):
    param_values = list(results.keys())
    all_pressures = np.concatenate([results[val][frame_indices, :] for val in param_values])
    p_min = all_pressures.min()
    p_max = all_pressures.max()
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    ims = []
    for i, val in enumerate(param_values):
        ax = axes[i]
        p_grid = results[val][frame_indices[0], :].reshape(3, 3)
        im = ax.imshow(p_grid, cmap='jet', origin='lower', vmin=p_min, vmax=p_max)
        ims.append(im)
        ax.set_title(f'{param_name}={val:.3f} {unit}')
        ax.axis('off')
    
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(ims[0], cax=cbar_ax)
    cbar.set_label('Pressure (psi)', fontsize=12)
    
    def update(frame):
        idx = frame_indices[frame]
        for i, val in enumerate(param_values):
            p_grid = results[val][idx, :].reshape(3, 3)
            ims[i].set_data(p_grid)
        fig.suptitle(f'Time: {times[idx]:.2f} days', fontsize=16)
        return ims
    
    ani = FuncAnimation(fig, update, frames=num_frames, interval=100, blit=False)
    ani.save(f'sensitivity_{param_name.replace(" ", "_")}_multi_time_lapse.mp4', writer='ffmpeg')
    plt.close()

# Define parameters for sensitivity analysis
parameters = [
    {'name': 'Permeability', 'key': 'k', 'values': np.linspace(20, 200, 10), 'unit': 'md'},
    {'name': 'Porosity', 'key': 'phi', 'values': np.linspace(0.15, 0.30, 10), 'unit': ''},
    {'name': 'Well Rate', 'key': 'q', 'values': np.linspace(-100, -2000, 10), 'unit': 'STB/day'},
    {'name': 'Formation Volume Factor', 'key': 'B', 'values': np.linspace(1, 2, 10), 'unit': ''},
    {'name': 'Viscosity', 'key': 'mu', 'values': np.linspace(0.5, 5, 10), 'unit': 'cp'},
    {'name': 'Skin Factor', 'key': 's', 'values': np.linspace(-2, +2, 10), 'unit': ''},

]

# Generate sensitivity static plots and animations for each parameter
for param in parameters:
    results = {val: run_simulation({**params, param['key']: val}) for val in param['values']}
    plot_sensitivity_grids_param(results, param['name'], param['unit'])
    animate_sensitivity_multi(results, param['name'], param['unit'])
