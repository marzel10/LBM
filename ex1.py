# Iso-thermal 1D shock tube 
import numpy as np

# Defining the domain and constants 
dr = 1 
dt = 1
viscosity = 0.06

L = 800 * dr
c = np.array([-dr/dt, 0, dr/dt])
w = np.array([1/6, 2/3, 1/6])
c_s = dr/dt * np.sqrt(1/3)
beta = (viscosity/(dt*c_s**2)+0.5)**(-1)/2

# Implement initial conditions 
def initial_conditions(x):
    rho = np.zeros_like(x, dtype=np.float64)
    u = np.zeros_like(x, dtype=np.float64)

    # Left state
    rho[x < L/2] = 1.5
    # Right state
    rho[x >= L/2] = 1.0

    return rho, u

# Compute equilibrium state 
def equilibrium_population(rho, u):
    # The population shape is (N,3) with N grid points
    return w * rho[:, None] * (1 + c * u[:, None] / c_s**2 + (c**2-c_s**2)*u[:, None]**2/ (2 * c_s**4))

# Compute mirror state 
def mirror_population(rho, u, f):
     f_eq = equilibrium_population(rho, u)
     return 2*f_eq - f

# Compute collision step
def collision(rho, u, f):
    f_mirror = mirror_population(rho, u, f)
    return (1-beta)*f + beta * f_mirror

def streaming(f):
    f_post = f.copy()

    f[:, 0] = np.roll(f[:,0], -1)
    f[:, 2] = np.roll(f[:,2], 1)

    # Bounce-back boundary conditions
    f[0, 2] = f_post[0, 0]
    f[-1, 0] = f_post[-1, 2]

    return f
   

# Compute density and momentum 
def compute_macroscopic_variables(f):
    rho = np.sum(f, axis=1)
    u = np.sum(f * c, axis=1) / rho
    return rho, u

def simulate_lbm(num_steps):
    # Initialize the grid
    x = np.arange(0, L, dr)
    shock_positions = []

    rho, u = initial_conditions(x)
    f = equilibrium_population(rho, u)

    shock_positions.append(compute_shock_position(rho, x))

    for step in range(num_steps):
        # Collision step
        f = collision(rho, u, f)

        # Streaming step
        f = streaming(f)

        # Compute macroscopic variables
        rho, u = compute_macroscopic_variables(f)

        shock_positions.append(compute_shock_position(rho, x))

    return x, rho, u, shock_positions

def compute_shock_position(rho, x):
    # find where the schock is 
    shock_index = np.argmax(np.abs(np.gradient(rho)))
    shock_position = x[shock_index]
    return shock_position

def find_speed_of_sound(shock_positions):
    v = (shock_positions[-1] - shock_positions[20]) / (len(shock_positions) - 1)
    return v

def main():
    num_steps = 100
    x, rho, u, shock_positions = simulate_lbm(num_steps)

    v_sound = find_speed_of_sound(shock_positions)
    print(f"Speed of sound: {v_sound:.4f} units per time step")
    print(f"Expected speed of sound: {c_s:.4f} units per time step")
    print(f"Difference: {abs(v_sound - c_s):.4f} units per time step")

    # Plot the results
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 3, 1)
    plt.scatter(x, rho)
    plt.title('Density')
    plt.xlabel('Position')
    plt.ylabel('Density')

    plt.subplot(1, 3, 2)
    plt.plot(x, u)
    plt.title('Velocity')
    plt.xlabel('Position')
    plt.ylabel('Velocity')

    plt.subplot(1, 3, 3)
    plt.plot(shock_positions)
    plt.title('Shock Position')
    plt.xlabel('Time')
    plt.ylabel('Position')

    plt.tight_layout()
    plt.show()

def animate(num_steps, steps_per_frame=10):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    # Initialize the grid
    x = np.arange(0, L, dr)

    rho, u = initial_conditions(x)
    f = equilibrium_population(rho, u)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    line1, = ax1.plot(x, rho, '.', markersize=2)
    ax1.set_title('Density')
    ax1.set_xlabel('Position')
    ax1.set_ylabel('Density')
    ax1.set_ylim(0.9, 1.6)
    time_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes)

    line2, = ax2.plot(x, u)
    ax2.set_title('Velocity')
    ax2.set_xlabel('Position')
    ax2.set_ylabel('Velocity')
    ax2.set_ylim(-0.1, 0.3)

    def update(frame):
        nonlocal f, rho, u
        # Several LB steps per frame, since redrawing is the bottleneck
        for _ in range(steps_per_frame):
            # Collision step
            f = collision(rho, u, f)

            # Streaming step
            f = streaming(f)

            # Compute macroscopic variables
            rho, u = compute_macroscopic_variables(f)

        line1.set_ydata(rho)
        line2.set_ydata(u)
        time_text.set_text(f't = {(frame + 1) * steps_per_frame}')
        return line1, line2, time_text

    ani = FuncAnimation(fig, update, frames=num_steps // steps_per_frame, interval=10, blit=True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
    #animate(num_steps=100)