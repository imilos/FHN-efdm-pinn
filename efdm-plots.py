import numpy as np
import matplotlib.pyplot as plt

# Constants
T = 5
mju = 0.75

def analytical(x,t):
    return 0.5 + 0.5 * np.tanh( 1/(2.*np.sqrt(2.)) * (x-(2.*mju-1)/np.sqrt(2.)*t) )

#def analytical(x, t):
#    return mju/2 + mju/2 * np.tanh(mju/2*(x - (3 - mju)*np.sin(t)))

# Load the data
#data = np.loadtxt('T2_1_New.DAT')
data = np.loadtxt('sveta/f14.dat')

# Extract columns
x = data[:, 0]      # Spatial coordinates
t = data[:, 1]      # Time values  
u = data[:, 2]      # Solution values

# Find unique time steps and spatial points
unique_t = np.unique(t)
unique_x = np.unique(x)

print(f"Number of time steps: {len(unique_t)}")
print(f"Number of spatial points: {len(unique_x)}")
print(f"Time range: {unique_t[0]} to {unique_t[-1]}")
print(f"Total data points: {len(data)}")

params = {'legend.fontsize': 'x-large',
#          'figure.figsize': (15, 5),
         'axes.labelsize': 'xx-large',
         'axes.titlesize':'xx-large',
         'xtick.labelsize':'x-large',
         'ytick.labelsize':'x-large'}
plt.rcParams.update(params)

# Reshape into 2D array for heatmap
u_2d = u.reshape(len(unique_t), len(unique_x))

# Create meshgrid for analytical solution
X, T_grid = np.meshgrid(unique_x, unique_t)

# Calculate analytical solution on the same grid
u_analytical_2d = analytical(X, T_grid)

# Calculate absolute error
error_2d = np.abs(u_2d - u_analytical_2d)

# Calculate overall L2 error
l2_error = np.sqrt(np.mean((u_2d - u_analytical_2d)**2))
print(f"Overall L2 Error: {l2_error:.6e}")

# Plot solution heatmap
plt.figure(figsize=(10, 6))
plt.contourf(unique_x, unique_t, u_2d, levels=50, cmap='hot')
plt.colorbar(label='u(x,t)')
plt.xlabel('x')
plt.ylabel('Time t')
plt.title('Numerical Solution from Data File')
plt.show()

# Plot absolute error heatmap
plt.figure(figsize=(10, 6))
plt.contourf(unique_x, unique_t, error_2d, levels=50, cmap='hot')
plt.colorbar(label='Absolute Error')
plt.xlabel('x')
plt.ylabel('Time t')
plt.title(f'EFDM - Absolute Error Test Problem 1')
plt.show()

#
# Extract front position 
#
time_points = unique_t
x_front_numerical = []
x_front_analytical = []

for i, t_val in enumerate(time_points):
    # Get numerical solution at this time
    u_at_t = u_2d[i, :]
    
    # Find where u crosses mju/2 (wave front)
    cross_idx = np.where(np.diff(np.sign(u_at_t - 0.5)))[0]
    #cross_idx = np.where(np.diff(np.sign(u_at_t - mju/2)))[0]
    if len(cross_idx) > 0:
        # Interpolate to get exact x position
        x_cross = unique_x[cross_idx[0]] + (unique_x[1] - unique_x[0]) * (0.5 - u_at_t[cross_idx[0]]) / (u_at_t[cross_idx[0]+1] - u_at_t[cross_idx[0]])
        #x_cross = unique_x[cross_idx[0]] + (unique_x[1] - unique_x[0]) * (mju/2 - u_at_t[cross_idx[0]]) / (u_at_t[cross_idx[0]+1] - u_at_t[cross_idx[0]])
        x_front_numerical.append(x_cross)
    else:
        x_front_numerical.append(np.nan)
    
    # Analytical front position
    x_analytical = (2.*mju - 1)/np.sqrt(2.) * t_val
    #x_analytical = (3 - mju) * np.sin(t_val)
    x_front_analytical.append(x_analytical)

# Calculate phase errors
phase_errors = np.array(x_front_numerical) - np.array(x_front_analytical)

# Plot results
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(time_points, x_front_numerical, 'o-', label='Numerical front', markersize=4)
plt.plot(time_points, x_front_analytical, '--', label='Analytical front')
plt.xlabel('Time t')
plt.ylabel('Front position x_f(t)')
plt.legend()
plt.title('EFDM - Test Problem 1')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(time_points, phase_errors, 'ro-', markersize=4)
plt.xlabel('Time t')
plt.ylabel('Phase error')
plt.title('EFDM - Phase Error Test Problem 1')
plt.grid(True)

plt.tight_layout()
plt.show()

# Print phase error statistics
print(f"\nPhase Error Analysis:")
print(f"Average phase error: {np.nanmean(np.abs(phase_errors)):.6f}")
print(f"RMS phase error: {np.sqrt(np.nanmean(phase_errors**2)):.6f}")
print(f"Maximum phase error: {np.nanmax(np.abs(phase_errors)):.6f}")

################################################################################
# Confirm order with grid refinement
################################################################################

# File list with refinement levels
files = [
    {'filename': 'sveta/f11.dat', 'dx': 1.0, 'label': 'Δx, Δt'},
    {'filename': 'sveta/f12.dat', 'dx': 0.5, 'label': 'Δx/2, Δt/2'},
    {'filename': 'sveta/f14.dat', 'dx': 0.25, 'label': 'Δx/4, Δt/4'},
    {'filename': 'sveta/f14.dat', 'dx': 0.125, 'label': 'Δx/8, Δt/8'}
]

# Store results
results = []

for file_info in files:
    try:
        # Load the data
        data = np.loadtxt(file_info['filename'])
        print(file_info['filename'])
        
        # Extract columns
        x = data[:, 0]
        t = data[:, 1]  
        u = data[:, 2]
        
        # Find unique time steps and spatial points
        unique_t = np.unique(t)
        unique_x = np.unique(x)
        
        # Reshape into 2D array
        u_2d = u.reshape(len(unique_t), len(unique_x))
        
        # Create meshgrid for analytical solution
        X, T_grid = np.meshgrid(unique_x, unique_t)
        
        # Calculate analytical solution
        u_analytical_2d = analytical(X, T_grid)
        
        # Calculate L2 error
        l2_error = np.sqrt(np.mean((u_2d - u_analytical_2d)**2))
        
        # Store results
        results.append({
            'label': file_info['label'],
            'dx': file_info['dx'],
            'l2_error': l2_error
        })
        
    except FileNotFoundError:
        print(f"File {file_info['filename']} not found!")
        continue

# Print convergence table
print("CONVERGENCE ANALYSIS")
print("="*50)
print(f"{'Grid':<12} {'Δx':<8} {'L2 Error':<12} {'Rate':<8}")
print("-" * 50)

for i in range(len(results)):
    if i == 0:
        rate_str = '-'
    else:
        rate = np.log(results[i-1]['l2_error'] / results[i]['l2_error']) / np.log(2)
        rate_str = f"{rate:.2f}"
    
    print(f"{results[i]['label']:<12} {results[i]['dx']:<8.3f} "
          f"{results[i]['l2_error']:<12.2e} {rate_str:<8}")

print("="*50)
print("Expected rate for 2nd order scheme: 2.00")


#
# Stampanje serija
#

t_target = 0.05
# find closest available time index
idx_t = np.argmin(np.abs(unique_t - t_target))
t_closest = unique_t[idx_t]

# numerical solution at that time
u_at_t = u_2d[idx_t, :]

# desired x points
desired_x = np.arange(-10, 11, 2)

# interpolate u onto desired_x (works if unique_x is sorted)
u_at_desired_x = np.interp(desired_x, unique_x, u_at_t)

# print to screen
print(f"\nValues at t = {t_closest:.6f} (closest to {t_target}):")
print(f"{'x':>8} {'u':>14}")
for xi, ui in zip(desired_x, u_at_desired_x):
    print(f"{xi:8.3f} {ui:14.6e}")

