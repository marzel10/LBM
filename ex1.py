# Iso-thermal 1D shock tube 
import numpy as np

# Defining the domain and constants 
dr = 1 
dt = 1
viscosity = 1e-5 #0.06
rho_L = 1.5
rho_R = 1.0

L = 800 * dr
c = np.array([-dr/dt, 0, dr/dt])
w = np.array([1/6, 2/3, 1/6])
c_s = dr/dt * np.sqrt(1/3)
beta = (viscosity/(dt*c_s**2)+0.5)**(-1)/2
print(beta)


# Solution for validation:
rho_m = 1.2245327198503737
u_m = c_s * np.log(rho_L/rho_m)
s = 1.1065860652702866 * c_s
def compute_exact_solution(x: np.ndarray, t: float):
    rho = np.zeros_like(x, dtype=np.float64)
    u = np.zeros_like(x, dtype=np.float64)

    if t == 0:
        rho[x < L/2] = rho_L
        rho[x >= L/2] = rho_R
        return rho, u

    xi = (x-L/2)/t
    # Left state
    rho[xi < -c_s] = rho_L
    u[xi < -c_s] = 0.0

    # Rarefaction fan
    interval = (xi >= -c_s) & (xi < u_m - c_s)
    rho[interval] = rho_L * np.exp(-(xi[interval]/c_s+1))
    u[interval] = xi[interval] + c_s

    # Middle state
    rho[(u_m-c_s<=xi) & (xi<s)] = rho_m
    u[(u_m-c_s<=xi) & (xi<s)] = u_m

    # Right state
    rho[xi >= s] = rho_R
    u[xi >= s] = 0.0

    return rho, u

# Implement initial conditions 
def initial_conditions(x):
    rho = np.zeros_like(x, dtype=np.float64)
    u = np.zeros_like(x, dtype=np.float64)

    # Left state
    rho[x < L/2] = rho_L
    # Right state
    rho[x >= L/2] = rho_R

    return rho, u

# Compute equilibrium state 
def equilibrium_population(rho, u, order:int):
    # The population shape is (N,3) with N grid points
    O0 = 1
    O1 = (c * u[:, None] / c_s**2)
    O2 = ((c**2-c_s**2)*u[:, None]**2/ (2 * c_s**4))
    
    if order == 1:
        return w * rho[:, None] * (O0 + O1)
    else:
        return w * rho[:, None] * (O0 + O1 + O2)


# Compute mirror state 
def mirror_population(rho, u, f, order:int):
     
     f_eq = equilibrium_population(rho, u, order=order)
     return 2*f_eq - f

# Compute collision step
def collision(rho, u, f, order:int):
    f_mirror = mirror_population(rho, u, f, order)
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

def simulate_lbm(num_steps, order:int):
    # Initialize the grid
    x = np.arange(0, L, dr)
    shock_positions = np.zeros(num_steps + 1)
    rho_m = np.zeros(num_steps + 1)

    rho, u = initial_conditions(x)
    
    f = equilibrium_population(rho, u, order=order)

    shock_positions[0] = compute_shock_position(rho, x)

    for step in range(num_steps):
        # Collision step
        f = collision(rho, u, f, order=order)

        # Streaming step
        f = streaming(f)

        # Compute macroscopic variables
        rho, u = compute_macroscopic_variables(f)
        rho_m_instance = rho[L/2 <= x][0]  # Density at the middle of the domain
        rho_m[step + 1] = rho_m_instance # should be constant accross the steps 

        shock_positions[step + 1] = compute_shock_position(rho, x)

    return x, rho, u, shock_positions, rho_m

def compute_shock_position(rho, x):
    # find where the schock is (it pgoes to the right so only x>L/2 are taken into account)
    rho_right = rho[x > L/2]
    x_right = x[x > L/2]
    shock_index = np.argmax(np.abs(np.gradient(rho_right)))
    shock_position = x_right[shock_index]
    return shock_position

def find_speed_of_sound(shock_positions, times, rho_m, t_min=100, t_max=600):
    # find the slope avoiding initial transients and the last few points where the shock is hitting the boundary
    mask = (times >= t_min) & (times <= t_max)
    shock_positions = np.array(shock_positions)[mask]
    u_s = np.polyfit(times[mask], shock_positions, 1)[0]
    c_s = u_s * np.sqrt(rho_R / np.mean(rho_m[mask]))
    return c_s

def main_shock_tube(order:int):
    num_steps = 600
    x, rho, u, shock_positions, rho_m = simulate_lbm(num_steps, order=order)
   
    times = np.arange(0, num_steps + 1) * dt
    v_sound = find_speed_of_sound(shock_positions, times, rho_m)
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

def animate_shock_tube(num_steps, order:int, steps_per_frame=1):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    # Initialize the grid
    x = np.arange(0, L, dr)

    rho, u = initial_conditions(x)
    f = equilibrium_population(rho, u, order=order)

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

    line3, = ax2.plot(x, u, 'r.', label='Exact Solution', markersize=2)
    line4, = ax1.plot(x, rho, 'r.', label='Exact Solution', markersize=2)
    ax1.legend()
    ax2.legend()


    def update(frame):
        nonlocal f, rho, u
        if frame == 0:
            rho, u = initial_conditions(x)
            f = equilibrium_population(rho, u, order=order)
        # Several LB steps per frame, since redrawing is the bottleneck
        for step in range(steps_per_frame):
            # Collision step
            f = collision(rho, u, f, order=order)

            # Streaming step
            f = streaming(f)

            # Compute macroscopic variables
            rho, u = compute_macroscopic_variables(f)

            # Computing exact solution for comparison
            t = (frame * steps_per_frame + step + 1) * dt
            rho_exact, u_exact = compute_exact_solution(x, t)

        line1.set_ydata(rho)
        line2.set_ydata(u)
        line3.set_ydata(u_exact)
        line4.set_ydata(rho_exact)
        time_text.set_text(f't = {(frame + 1) * steps_per_frame}')
        return line1, line2, line3, line4, time_text

    ani = FuncAnimation(fig, update, frames=num_steps // steps_per_frame, interval=10, blit=True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main_shock_tube(2)
    main_shock_tube(1)
    animate_shock_tube(num_steps=600, order=2)
    animate_shock_tube(num_steps=600, order=1)


    # First order solution eliminates the advection term in NS equations therefore the flow does not carry the momentum of the gas
    # Advection term speeds the shock up because it also moves with the flow 
    # with low viscosity beta is approx 1 and the populations are just mirrorer around the equilibrium, the energy is not dissipated
    # near the shock you see fresh, concentrated oscillations, and far behind it you see old, spread-out ones
    # https://claude.ai/share/640dc0ac-170d-4e5e-8bbc-60aa5599c435
    
    '''

    Speed of sound: 0.5773 units per time step
    Expected speed of sound: 0.5774 units per time step
    Difference: 0.0001 units per time step
    Speed of sound: 0.5164 units per time step
    Expected speed of sound: 0.5774 units per time step
    Difference: 0.0610 units per time step

    '''



    