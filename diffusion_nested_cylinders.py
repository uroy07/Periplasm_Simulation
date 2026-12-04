import numpy as np
from scipy.special import j0, j1, jn, y0, y1, yn
import matplotlib.pyplot as plt
from scipy.integrate import simpson

#generates timepoints
def getTimes(nSteps, dt):
    times =[0]
    for num in range(nSteps):
        times.append(times[num] + dt)

    return times

def cylinder_shell(x, y, z, nSteps, D, dt, R1, R2, L):
    #initializing position
    positions = [[x], [y], [z]]
    xNew, yNew, zNew = x, y, z

    for num in range(nSteps):
        #finding next position
        xNew += np.sqrt(2 * D * dt) * np.random.randn()#use same seed for debugging
        yNew += np.sqrt(2 * D * dt) * np.random.randn()
        zNew += np.sqrt(2 * D * dt) * np.random.randn()

        magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)

        #continuing to reflect until within bounds
        while(magnitudeNew > R2 or magnitudeNew < R1 or zNew<0 or zNew>L):
            unitNewX, unitNewY = xNew / magnitudeNew, yNew / magnitudeNew

            if(magnitudeNew > R2):
                d = magnitudeNew - R2
                xNew, yNew = xNew - 2 * d * unitNewX, yNew - 2 * d * unitNewY
            elif(magnitudeNew < R1):
                d = R1 - magnitudeNew
                xNew, yNew = xNew + 2 * d * unitNewX, yNew + 2 * d * unitNewY

            if(zNew <0 or zNew>L):
                zNew = zNew % L

            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)

        #tracking positions
        positions[0].append(xNew)
        positions[1].append(yNew)
        positions[2].append(zNew)

    return positions

#using Newton Raphson to find roots
def newton_raphson(x, R1, R2, tol = 1e-8, M = 200):
    for i in range(M):
        fx = j1(R1 * x) * y1(R2 * x) - y1(R1 * x) * j1(R2 * x)
        dfx = 0.5 * R1 * (j0(R1 * x) - jn(2, R1 * x)) * y1(R2 * x) + j1(R1 * x) * (y0(R2 * x) - yn(2, R2 * x)) * R2 * 0.5 - 0.5 * (y0(R1 * x) - yn(2, R1 * x)) * R1 * j1(R2 * x) - y1(R1 * x) * (j0(R2 * x ) - jn(2, R2 * x)) * R2 * 0.5

        if dfx == 0:
            return None
        
        x1 = x - fx/dfx

        if abs(x1 - x) < tol:
            return x1
        
        x = x1

    return None

#calculates the concentration at a specific time and position
def ccylinders_calc_conc(t, N, D, R1, R2, r, rprime, alphas):
    conc = 0
    for alpha in alphas:
        F_alpha = alpha ** 4 * (j1(R1 * alpha) ** 2 - j1(R2 * alpha) ** 2)
        C0_r = alpha * (j0(r * alpha) * y1(R1 * alpha) - y0(r * alpha) * j1(R1 * alpha)) 
        C0_rprime = alpha * (j0(rprime * alpha) * y1(R1 * alpha) - y0(rprime * alpha) * j1(R1 * alpha))
        term = N  * np.pi / 4 * 1 / F_alpha * alpha ** 4 * j1(R2 * alpha) ** 2 * C0_r * C0_rprime * np.exp(-D * alpha ** 2 * t)
        conc += term

    return conc + N / (np.pi * (R2 ** 2 - R1 ** 2))

#calculates rmsrd at a specific time
def ccylinders_rmsrd_analytical(t, N, D, R1, R2, r0, r_values, alphas):
    v_r_t = np.array([ccylinders_calc_conc(t, N, D, R1, R2, r, r0, alphas) for r in r_values])
    
    r_squared_v =  r_values ** 3 * v_r_t
    r_v = r_values * v_r_t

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
    R2 = 0.50
    D = 0.7
    L = 3
    dt = 0.000001

    timepoints = getTimes(steps, dt)
    rmsrd = [0] * (steps + 1)
    
    for i in range(N):
        positions = cylinder_shell(0, 0.48, 1, steps, D, dt, R1, R2, L)
        if (i + 1) % 10 == 0:
            print("Particle number " + str(i + 1) + " of " + str(N) + " has been simulated using the overshoot.")
        for j in range(steps + 1):
            rmsrd[j] += (positions[0][j]) ** 2 + (positions[1][j]) ** 2

    for i in range(steps + 1):
        rmsrd[i] = np.sqrt(rmsrd[i]/N)
    """
    #finding analytical rmsd
    #initial guesses for alphas
    x = np.linspace(0.1, 15800, num = 100000)
    y = j1(R1 * x) * y1(R2 * x) - j1(R2 * x) * y1(R1 * x)
    indices = np.where(np.diff(np.sign(y)))[0]

    alphas = []

    for guess in x[indices]:
        root = newton_raphson(guess, R1, R2)

        #Append only unique positive roots
        if root is not None and root > 0 and (len(alphas) == 0 or abs(root - alphas[-1]) > 1e-8):
            alphas.append(root) 
    
    r_values = np.linspace(R1, R2, 1000)
    rmsrd_an = [ccylinders_rmsrd_analytical(t, N, D, R1, R2, R1, r_values, alphas) for t in timepoints]

    #graphing MSD vs time
    plt.plot(timepoints, np.array(rmsrd) - R1, label = "Simulation")
    plt.plot(timepoints, np.array(rmsrd_an) - R1, label = "Theory")
    plt.xlabel("Time (s)")
    plt.ylabel("Root Mean Squared Radial Displacement (um)")
    plt.legend()
    #plt.title("Concentric Cylinders, Timestep: " + str(dt) + ", D: " + str(D) + ", R1: " + str(R1) + ", R2: " + str(R2) + ", Steps: " + str(steps) + ", N: " + str(N))
    plt.show()
    """
    #plotting cylindrical mesh
    theta = np.linspace(0, 2 * np.pi, 50)
    z = np.linspace(0, L, 50)

    theta, z = np.meshgrid(theta, z)

    x = R1 * np.cos(theta)
    y = R1 * np.sin(theta)
    x2 = R2 * np.cos(theta)
    y2 = R2 * np.sin(theta) 
       
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_wireframe(x, y, z, color='gray', linewidth=0.2)
    ax.plot_wireframe(x2, y2, z, color='gray', linewidth=0.2)
    ax.set_box_aspect([1, 1, L])

    #graphing trajectories of four particles
    positions2 = cylinder_shell(-0.49, 0, 2, steps, D, dt, R1, R2, L)
    positions3 = cylinder_shell(0.48, 0, 0.25, steps, D, dt, R1, R2, L)
    positions4 = cylinder_shell(0, -0.5, 1.5, steps, D, dt, R1, R2, L)

    ax.plot(
        positions[0],
        positions[1],
        positions[2]
    )
    ax.plot(
        positions2[0],
        positions2[1],
        positions2[2]
    )
    ax.plot(
        positions3[0],
        positions3[1],
        positions3[2]
    )
    ax.plot(
        positions4[0],
        positions4[1],
        positions4[2]
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Trajectories of Four Particles Staring at Different Points")
    plt.show()

if __name__ == "__main__":
    main()