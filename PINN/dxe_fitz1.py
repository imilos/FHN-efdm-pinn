import deepxde as dde
import numpy as np
from scipy.io import loadmat
from deepxde.backend import tf
import matplotlib.pyplot as plt

geom = dde.geometry.Interval(-10, 10)
timedomain = dde.geometry.TimeDomain(0, 0.05)
geomtime = dde.geometry.GeometryXTime(geom, timedomain)

# Constants
T=0.05
mju=0.75
dt_test=0.001

n_test=int(T/dt_test)+1
print("ntest=", n_test)


def pde(x, u):
#    alpha = tf.cos(x[:,1:2])
#    beta = -tf.cos(x[:,1:2])
#    gamma = -2*tf.cos(x[:,1:2])
    alpha = tf.cos(x[:,1:2])
    beta = -tf.cos(x[:,1:2])
    gamma = 2*tf.cos(x[:,1:2])


    du_t = dde.grad.jacobian(u, x, i=0, j=1)
    du_xx = dde.grad.hessian(u, x, i=0, j=0)
    du_x = dde.grad.jacobian(u, x, i=0, j=0)

    return du_t - alpha*du_xx - beta*du_x  - gamma*u*(u-mju)*(1-u)

# Analiticko resenje za TF
def func(x):
    return mju/2 + mju/2 * tf.tanh( mju/2*(x[:,0:1]-(3-mju)*tf.sin(x[:,1:2])) )

def analytical(x,t):
    return mju/2 + mju/2 * np.tanh( mju/2*(x-(3-mju)*np.sin(t)) )

bc = dde.icbc.DirichletBC(geomtime, func, lambda _, on_boundary: on_boundary)
ic = dde.icbc.IC(geomtime, lambda x: mju/2 + mju/2 * tf.tanh( mju*x[:,0:1]/2 ), lambda _, on_initial: on_initial)

data = dde.data.TimePDE(geomtime, pde, [bc,ic], num_domain=8000, num_boundary=400, num_initial=800)

net = dde.nn.FNN([2] + [30] * 3 + [1], "tanh", "Glorot normal")
model = dde.Model(data, net)

model.compile("adam", lr=1e-3)
model.train(epochs=40000)
model.compile("L-BFGS")
losshistory, train_state = model.train()
dde.saveplot(losshistory, train_state, issave=True, isplot=True)

# 2D grafik
x_test, t_test = np.meshgrid(
                np.linspace(-10, 10, n_test),
                np.linspace(0, T, n_test))

X = np.vstack((np.ravel(x_test), np.ravel(t_test))).T
U = model.predict(X)

# Convert to heatmap format
U_heatmap = U.reshape(x_test.shape)
U_analytical_heatmap = analytical(x_test, t_test)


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
plt.title('PINN - Test Problem 2')
plt.show()

# Calculate L2 norm error at each space-time point (absolute error)
l2_error_heatmap = np.abs(U_heatmap - U_analytical_heatmap)

# Plot L2 error heatmap
plt.figure(figsize=(10, 6))
plt.contourf(x_test, t_test, l2_error_heatmap, levels=50, cmap='hot')
plt.colorbar(label='Absolute Error')
plt.xlabel('x')
plt.ylabel('Time t')
plt.title('PINN - Absolute Error Test Problem 2')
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

    # Find where u crosses mju/2 (wave front)
    cross_idx = np.where(np.diff(np.sign(u_pinn - mju/2)))[0]
    if len(cross_idx) > 0:
        # Interpolate to get exact x position
        expected_x = (3 - mju) * np.sin(t)
        # Find which crossing is closest to the expected analytical position
        closest_idx = np.argmin(np.abs(x_points[cross_idx] - expected_x))
        x_cross = x_points[cross_idx[closest_idx]] + (x_points[1] - x_points[0]) * (mju/2 - u_pinn[cross_idx[closest_idx]]) / (u_pinn[cross_idx[closest_idx]+1] - u_pinn[cross_idx[closest_idx]])

        #x_cross = x_points[cross_idx[0]] + (x_points[1] - x_points[0]) * (mju/2 - u_pinn[cross_idx[0]]) / (u_pinn[cross_idx[0]+1] - u_pinn[cross_idx[0]])
        x_front_pinn.append(x_cross[0])
    else:
        x_front_pinn.append(np.nan)

    # Analytical front position (from your equation: u=0.5 when argument=0)
    x_analytical = (3 - 0.75) * np.sin(t) 
    x_front_analytical.append(x_analytical)

# Calculate phase errors
phase_errors = np.array(x_front_pinn) - np.array(x_front_analytical)

# Plot results
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(time_points, x_front_pinn, 'o-', label='PINN Test Problem 2')
plt.plot(time_points, x_front_analytical, '--', label='Analytical front')
plt.xlabel('Time t')
plt.ylabel('Front position x_f(t)')
plt.legend()
plt.grid(True)
plt.title('PINN - Test Problem 2')

plt.subplot(1, 2, 2)
plt.plot(time_points, phase_errors, 'ro-')
plt.xlabel('Time t')
plt.ylabel('Phase error')
plt.title('PINN - Phase Error Test Problem 2')
plt.grid(True)

plt.tight_layout()
plt.show()

print(f"Average phase error Case 2: {np.nanmean(np.abs(phase_errors)):.6f}")

#
# 2D Graphs
#
for i in [1, 10, 50]:
    t = str(round(dt_test*i, 3))
    x1, u1 = X[n_test*i:n_test*(i+1),0], U[n_test*i:n_test*(i+1)].ravel()

    x_int = np.linspace(-10, 10, 11)
    u1_intp = np.interp(x_int, x1, u1)
    u2 = analytical(x_int, dt_test*i)

    data = np.column_stack((x_int, u1_intp, u2))
    np.savetxt('fitz1-' + t + '.csv', data, delimiter=',')
    plt.plot(x_int, u1_intp, 'o', label='T=' + t)
    plt.plot(x_int, u2, label='T=' + t + " analytical")

plt.title("FitzHugh-Nagumo equation 2")
plt.xlabel("x")
plt.ylabel("u(x,t)")
plt.legend()
plt.show()

#
# Stampanje serija
#
# Print values at t=0.001 for x from -10 to 10 with step 2
t_target = 0.001
x_values = np.arange(-10, 10.1, 2)  # -10, -8, -6, ..., 8, 10

# Create test points
test_points = np.column_stack((x_values, np.full_like(x_values, t_target)))

# Predict
U_values = model.predict(test_points)

# Print results
print(f"\nU(x, t={t_target}):")
print("x\t\tU(x,t)")
print("-" * 20)
for x, u in zip(x_values, U_values):
    print(f"{x:.1f}\t\t{u[0]:.6f}")

t_target = 0.01
x_values = np.arange(-10, 10.1, 2)  # -10, -8, -6, ..., 8, 10

# Create test points
test_points = np.column_stack((x_values, np.full_like(x_values, t_target)))

# Predict
U_values = model.predict(test_points)

# Print results
print(f"\nU(x, t={t_target}):")
print("x\t\tU(x,t)")
print("-" * 20)
for x, u in zip(x_values, U_values):
    print(f"{x:.1f}\t\t{u[0]:.6f}")

t_target = 0.05
x_values = np.arange(-10, 10.1, 2)  # -10, -8, -6, ..., 8, 10

# Create test points
test_points = np.column_stack((x_values, np.full_like(x_values, t_target)))

# Predict
U_values = model.predict(test_points)

# Print results
print(f"\nU(x, t={t_target}):")
print("x\t\tU(x,t)")
print("-" * 20)
for x, u in zip(x_values, U_values):
    print(f"{x:.1f}\t\t{u[0]:.6f}")

