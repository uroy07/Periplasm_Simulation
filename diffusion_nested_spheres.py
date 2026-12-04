import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson

#generates timepoints
def getTimes(nSteps, dt):
    times =[0]
    for num in range(nSteps):
        times.append(times[num] + dt)

    return times

def sphere_shell(x, y, z, nSteps, D, dt, R1, R2):
    #initializing position
    positions = [[x, y, z]]
    xNew, yNew, zNew = x, y, z
    
    for num in range(nSteps):
        #finding next position
        xNew += np.sqrt(2 * D * dt) * np.random.randn()
        yNew += np.sqrt(2 * D * dt) * np.random.randn()
        zNew += np.sqrt(2 * D * dt) * np.random.randn()
        
        magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + zNew ** 2)

        #continuing to reflect until within bounds
        while(magnitudeNew > R2 or magnitudeNew < R1):
            unitNewX, unitNewY, unitNewZ = xNew / magnitudeNew, yNew / magnitudeNew, zNew / magnitudeNew

            if(magnitudeNew > R2):
                d = magnitudeNew - R2
                xNew, yNew, zNew = xNew - 2 * d * unitNewX, yNew - 2 * d * unitNewY, zNew - 2 * d * unitNewZ
            else:
                d = R1 - magnitudeNew
                xNew, yNew, zNew = xNew + 2 * d * unitNewX, yNew + 2 * d * unitNewY, zNew + 2 * d * unitNewZ
            
            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + zNew ** 2)

        #tracking positions
        pointFinal = [xNew, yNew, zNew]
        positions.append(pointFinal)
        
    return positions

#using Newton Raphson to find roots
def newton_raphson(x1, R1, R2, M=100, tol = 1e-8):
    for i in range(M):
        fx = np.tan((R2 - R1) * x1) - x1 * (R2 - R1) / (1 + R1 * R2 * x1 ** 2)
        dfx = ((R2 - R1) / np.cos((R2 - R1) * x1) ** 2) - (R2 - R1) * (1 - R1 * R2 * x1 ** 2) / (1 + R1 * R2 * x1 ** 2) ** 2

        if dfx == 0:
            return None
        
        x2 = x1 - fx/dfx

        if(abs(x2 - x1) < tol):
            return x2
        
        x1 = x2
    return None

#calculates the concentration at a specific time and position
def cspheres_calc_conc(t, N, R1, R2, r0, r, D, alphas):
    conc_sum = 0

    for alpha in alphas:
        Rn_r = np.sqrt(1 + R2 ** 2 * alpha ** 2) * (np.sin((r - R1) * alpha) + R1 * alpha * np.cos((r - R1) * alpha)) / np.sqrt((R2 - R1) * ((R1 ** 2 * alpha ** 2 )+ 1) * ((R2 ** 2 * alpha ** 2) + 1) + (-R1 + R2) * (-1 + R1 * R2 * alpha ** 2))
        Rn_r0 = np.sqrt(1 + R2 ** 2 * alpha ** 2) * (np.sin((r0 - R1) * alpha) + R1 * alpha * np.cos((r0 - R1) * alpha)) / np.sqrt((R2 - R1) * ((R1 ** 2 * alpha ** 2 )+ 1) * ((R2 ** 2 * alpha ** 2) + 1) + (-R1 + R2) * (-1 + R1 * R2 * alpha ** 2))
        term = (N / (2 * np.pi * r * r0)) * np.exp(-D * alpha ** 2 * t) * Rn_r * Rn_r0
        conc_sum += term
        
    return conc_sum + 3 * N / (4 * np.pi * (R2 ** 3 - R1 ** 3))

#calculates rmsrd at a specific time
def cspheres_rmsrd_analytical(t, N, D, R1, R2, r0, r_values, alphas):
    v_r_t = np.array([cspheres_calc_conc(t, N, R1, R2, r0, r, D, alphas) for r in r_values])

    r_squared_v = r_values ** 4 * v_r_t
    r_v = r_values ** 2 * v_r_t

    num = simpson(r_squared_v, r_values)
    den = simpson(r_v, r_values)

    print("Analytical RMSD at Time " + str(t) + " has been calculated.")
    if num/den >= 0:
        return np.sqrt(num/den)
    
    return None

def main():
    #simulating particles
    steps = 10000
    N = 1000
    R1 = 0.48
    R2 = 0.5
    D = 0.7
    dt = 0.000001
    rmsr = [0] * (steps + 1)
    timepoints = getTimes(steps, dt)

    for i in range(N):
        positions = sphere_shell(0, R1, 0, steps, D, dt, R1, R2)
        if (i + 1) % 10 == 0:
            print("Particle number " + str(i + 1) + " of " + str(N) + " has been simulated using the overshoot.")
        for j in range(steps + 1):
            rmsr[j] += (positions[j][0]) ** 2 + (positions[j][1]) ** 2 + (positions[j][2]) ** 2

    for i in range(steps + 1):
        rmsr[i] = np.sqrt(rmsr[i]/N)
    """
    #analytical rmsd graph
    M = 100
    initial_guesses = [((1 + 2 * 0.999 * n) / (2 * (R2 - R1))) * np.pi for n in range(1, M+1)]
    
    alphas = []
    for guess in initial_guesses:
        root = newton_raphson(guess, R1, R2, M)
    
        #Append only unique positive roots
        if root is not None and root > 0 and (len(alphas) == 0 or abs(root - alphas[-1]) > 1e-8):
            alphas.append(root)

    r_values = np.linspace(R1, R2, 1000)
    rmsr_an = [cspheres_rmsrd_analytical(t, N, D, R1, R2, R1, r_values, alphas) for t in timepoints]

    #graphing Root Mean Squared Radial Displacement vs time
    plt.plot(timepoints, np.array(rmsr) - R1, label = "Simulation")
    plt.plot(timepoints, np.array(rmsr_an) - R1, label = "Theory")
    plt.xlabel("Time (s)")
    plt.ylabel("Root Mean Squared Radial Displacement (um)")
    #plt.title("Concentric Spheres, Timestep: " + str(dt) + ", D: " + str(D) + ", R1: " + str(R1) + ", R2: " + str(R2) + ", Steps: " + str(steps) + ", N: " + str(N))
    plt.legend()
    plt.show()
    """
    #creating a 3d spherical mesh
    theta = np.linspace(0, 2 * np.pi, 100)      
    phi = np.linspace(0, np.pi, 50)

    phi, theta = np.meshgrid(phi, theta)
    x = R1 * np.cos(theta) * np.sin(phi)
    y = R1 * np.sin(theta) * np.sin(phi)
    z = R1 * np.cos(phi)

    x2 = R2 * np.cos(theta) * np.sin(phi)
    y2 = R2 * np.sin(theta) * np.sin(phi)
    z2 = R2 * np.cos(phi)

    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_wireframe(x, y, z, color='gray', linewidth=0.2)
    ax.plot_wireframe(x2, y2, z2, color='gray', linewidth=0.2)

    ax.set_box_aspect([1,1,1])
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')

    #graphing trajectories of four particles
    positions = np.array(positions)
    positions2 = np.array(sphere_shell(-0.49, 0, 0, steps, D, dt, R1, R2))
    positions3 = np.array(sphere_shell(0, 0, -0.49, steps, D, dt, R1, R2))
    positions4 = np.array(sphere_shell(0, 0, 0.5, steps,  D, dt, R1, R2))

    ax.plot(
        positions[:,0],
        positions[:,1],
        positions[:,2]
    )
    ax.plot(
        positions2[:,0],
        positions2[:,1],
        positions2[:,2]
    )
    ax.plot(
        positions3[:,0],
        positions3[:,1],
        positions3[:,2]
    )
    ax.plot(
        positions4[:,0],
        positions4[:,1],
        positions4[:,2]
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Trajectories of Four Particles Staring at Different Points")
    ax.set_aspect("equal")
    plt.show()

if __name__ == "__main__":
    main()