import deepxde as dde
import numpy as np
from scipy.io import loadmat
from deepxde.backend import tf
import matplotlib.pyplot as plt

geom = dde.geometry.Interval(-10, 10)
timedomain = dde.geometry.TimeDomain(0, 5)
geomtime = dde.geometry.GeometryXTime(geom, timedomain)

# Constants
T=5.
mju=0.75
dt_test=0.05

n_test=int(T/dt_test)+1
print("ntest=", n_test)


def pde(x, u):
    du_t = dde.grad.jacobian(u, x, i=0, j=1)
    du_xx = dde.grad.hessian(u, x, i=0, j=0)
    return du_t - du_xx - u*(u-mju)*(1-u)

# Analiticko resenje za TF
def func(x):
    return 0.5 + 0.5 * tf.tanh( 1/(2.*tf.sqrt(2.)) * (x[:,0:1]-(2.*mju-1)/tf.sqrt(2.)*x[:,1:2]) )

def analytical(x,t):
    return 0.5 + 0.5 * np.tanh( 1/(2.*np.sqrt(2.)) * (x-(2.*mju-1)/np.sqrt(2.)*t) )

bc = dde.icbc.DirichletBC(geomtime, func, lambda _, on_boundary: on_boundary)
ic = dde.icbc.IC(geomtime, lambda x: 0.5 + 0.5 * tf.tanh( x[:,0:1]/(2.*tf.sqrt(2.)) ), lambda _, on_initial: on_initial)

data = dde.data.TimePDE(geomtime, pde, [bc,ic], num_domain=8000, num_boundary=400, num_initial=800)
#data = dde.data.TimePDE(geomtime, pde, [bc,ic], num_domain=1000, num_boundary=100, num_initial=100)

net = dde.nn.FNN([2] + [30] * 3 + [1], "tanh", "Glorot normal")
model = dde.Model(data, net)

model.compile("adam", lr=1e-3)#, loss_weights=[0.1,1,0.1])
model.train(epochs=40000)
model.compile("L-BFGS")
losshistory, train_state = model.train()
dde.saveplot(losshistory, train_state, issave=True, isplot=False)

# 2D grafik
x_test, t_test = np.meshgrid(
                np.linspace(-10, 10, n_test),
                np.linspace(0, T, n_test))

X = np.vstack((np.ravel(x_test), np.ravel(t_test))).T
U = model.predict(X)

# Convert to heatmap format
U_heatmap = U.reshape(x_test.shape)

params = {'legend.fontsize': 'x-large',
#          'figure.figsize': (15, 5),
         'axes.labelsize': 'xx-large',
         'axes.titlesize':'xx-large',
         'xtick.labelsize':'x-large',
         'ytick.labelsize':'x-large'}
plt.rcParams.update(params)


# Create heatmap
plt.figure(figsize=(10, 6))
plt.contourf(x_test, t_test, U_heatmap, levels=50, cmap='hot')
plt.colorbar(label='u(x,t)')
plt.xlabel('x')
plt.ylabel('Time t')
plt.title('PINN - Test Problem 1')
plt.show()

# Calculate pointwise errors
U_heatmap = U.reshape(x_test.shape)
U_analytical_heatmap = analytical(x_test, t_test)

# Calculate L2 norm error at each space-time point (absolute error)
l2_error_heatmap = np.abs(U_heatmap - U_analytical_heatmap)

# Plot L2 error heatmap
plt.figure(figsize=(10, 6))
plt.contourf(x_test, t_test, l2_error_heatmap, levels=50, cmap='hot')
plt.colorbar(label='Absolute Error')
plt.xlabel('x')
plt.ylabel('Time t')
plt.title('PINN - Aboslute Error Test Case 1')
plt.show()


#
# Extract front position x_f(t) where u(x,t) = 0.5
#
time_points = np.linspace(0, T, 50)
x_front_pinn = []
x_front_analytical = []

for t in time_points:
    # Create spatial points at this time
    x_points = np.linspace(-10, 10, 1001).reshape(-1, 1)
    t_points = np.full_like(x_points, t)
    X_time = np.hstack((x_points, t_points))
    
    # Get PINN solution
    u_pinn = model.predict(X_time).flatten()
    
    # Find where u crosses 0.5
    cross_idx = np.where(np.diff(np.sign(u_pinn - 0.5)))[0]
    if len(cross_idx) > 0:
        # Interpolate to get exact x position
        x_cross = x_points[cross_idx[0]] + (x_points[1] - x_points[0]) * (0.5 - u_pinn[cross_idx[0]]) / (u_pinn[cross_idx[0]+1] - u_pinn[cross_idx[0]])
        x_front_pinn.append(x_cross[0])
    else:
        x_front_pinn.append(np.nan)
    
    # Analytical front position (from your equation: u=0.5 when argument=0)
    x_analytical = (2*mju-1)/np.sqrt(2) * t
    x_front_analytical.append(x_analytical)

# Calculate phase errors
phase_errors = np.array(x_front_pinn) - np.array(x_front_analytical)

# Plot results
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(time_points, x_front_pinn, 'o-', label='PINN Test Problem 1')
plt.plot(time_points, x_front_analytical, '--', label='Analytical front')
plt.xlabel('Time t')
plt.ylabel('Front position x_f(t)')
plt.legend()
plt.grid(True)
plt.title('PINN - Test Problem 1')

plt.subplot(1, 2, 2)
plt.plot(time_points, phase_errors, 'ro-')
plt.xlabel('Time t')
plt.ylabel('Phase error')
plt.title('PINN - Phase Error Test Problem 1')
plt.grid(True)

plt.tight_layout()
plt.show()

print(f"Average phase error: {np.nanmean(np.abs(phase_errors)):.6f}")


#
# RMSE calculation
#
rmse_values = []
for i in [2, 20, 40, 60, 80, 100]:
    t = str(round(dt_test*i, 2))
    x1, u1 = X[n_test*i:n_test*(i+1),0], U[n_test*i:n_test*(i+1)].ravel()

    x_int = np.linspace(-10, 10, 11)
    u1_intp = np.interp(x_int, x1, u1)
    u2 = analytical(x_int, dt_test*i)

    # Calculate RMSE for this time slice
    rmse = np.sqrt(np.mean((u1_intp - u2)**2))
    rmse_values.append(rmse)

    data = np.column_stack((x_int, u1_intp, u2))
    np.savetxt('fitz-' + t + '.csv', data, delimiter=',')
    plt.plot(x_int, u1_intp, 'o', label='T=' + t)
    plt.plot(x_int, u2, label='T=' + t + " analytical")


# Print average RMSE
avg_rmse = np.mean(rmse_values)
print(f"AVERAGE RMSE: {avg_rmse:.6f}")

plt.title("FitzHugh-Nagumo equation")
plt.xlabel("x")
plt.ylabel("u(x,t)")
plt.legend()
#plt.show()

