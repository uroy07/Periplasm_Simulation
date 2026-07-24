import numpy as np
import matplotlib.pyplot as plt
from diffusion_nested_spheres import sphere_shell

#using Newton Raphson to find roots
def newton_raphson(x1, R1, R2, tol = 1e-8, M=200):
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

#finding concentration at a specific time and position
def calc_conc(t, N, R1, R2, r0, r, D, alphas):
    conc_sum = 0
    for alpha in alphas:
        Rn_r = np.sqrt(1 + R2 ** 2 * alpha ** 2) * (np.sin((r - R1) * alpha) + R1 * alpha * np.cos((r - R1) * alpha)) / np.sqrt((R2 - R1) * ((R1 ** 2 * alpha ** 2 )+ 1) * (R2 ** 2 * alpha ** 2) + (-R1 + R2) * (-1 + R1 * R2 * alpha ** 2))
        Rn_r0 = np.sqrt(1 + R2 ** 2 * alpha ** 2) * (np.sin((r0 - R1) * alpha) + R1 * alpha * np.cos((r0 - R1) * alpha)) / np.sqrt((R2 - R1) * ((R1 ** 2 * alpha ** 2 )+ 1) * (R2 ** 2 * alpha ** 2) + (-R1 + R2) * (-1 + R1 * R2 * alpha ** 2))
        term = (N / (2 * np.pi * r)) * np.exp(-D * alpha **2 * t) * Rn_r * Rn_r0
        conc_sum += term
    return conc_sum + 3 * N / (4 * np.pi * (R2 ** 3 - R1 ** 3))
                                            
def main():
    #initializing parameters
    M = 200
    radius_inner = 0.8
    radius_outer = 1
    timestep = 0.001
    N = 1000
    D = 0.5
    steps = 1000
    numbins=25

    #initial guesses based on asymptotes
    initial_guesses = [((1 + 2 * 0.999 * n) / (2 * (radius_outer - radius_inner))) * np.pi for n in range(1, M+1)]
    
    alphas = []
    for guess in initial_guesses:
        root = newton_raphson(guess, radius_inner, radius_outer)
    
        #Append only unique positive roots
        if root is not None and root > 0 and (len(alphas) == 0 or abs(root - alphas[-1]) > 1e-8):
            alphas.append(root)
    
    #finding concentrations for three different timepoints, throughout the space between the spheres
    concs1 = []
    concs2 = []
    concs3 = []
    positions = []

    i=0
    while(radius_inner + i * 0.0001 <= radius_outer):
        conc_t1 = calc_conc(timestep, N, radius_inner, radius_outer, radius_inner, radius_inner + i * 0.0001, D, alphas)
        conc_t2 = calc_conc(timestep * 2, N, radius_inner, radius_outer, radius_inner, radius_inner + i * 0.0001, D, alphas)
        conc_t3 = calc_conc(timestep * 5, N, radius_inner, radius_outer, radius_inner, radius_inner + i * 0.0001, D, alphas)
        
        concs1.append(conc_t1)
        concs2.append(conc_t2)
        concs3.append(conc_t3)
        positions.append(radius_inner + i * 0.0001)
        i += 1

    #finding concentration vs. position using the simulation
    distances = [[0 for j in range(N)] for i in range(steps + 1)]
    
    #sampling theta and phi from a uniform distribution so that initial positions are uniformly distributed around inner sphere
    phi = np.random.uniform(high=np.pi, size=N)
    theta = np.random.uniform(high=2*np.pi, size=N)

    for i in range(N):
        
        x = radius_inner * np.cos(theta[i]) * np.sin(phi[i])
        y = radius_inner * np.sin(theta[i]) * np.sin(phi[i])
        z = radius_inner * np.cos(phi[i])
    
        positions1 = sphere_shell(x, y, z, steps, D, timestep, radius_inner, radius_outer)

        for j in range(steps + 1):
            distances[j][i] = np.sqrt(positions1[j][0] ** 2 + positions1[j][1] ** 2 + positions1[j][2] ** 2)

    counts, bins = np.histogram(distances[1], bins=numbins, range=(radius_inner, radius_outer))
    counts1, bins = np.histogram(distances[2], bins=numbins, range=(radius_inner, radius_outer))
    counts2, bins = np. histogram(distances[5], bins=numbins, range=(radius_inner, radius_outer))
    countsAll = [counts, counts1, counts2]

    for time in range(3):
        for mols in range(len(countsAll[time])):
            vol = 4 / 3 * np.pi * (bins[mols + 1] ** 3 - bins[mols] ** 3)
            countsAll[time][mols] /= vol

    plt.stairs(countsAll[0], bins, label="t=0.001 (sim)", color="darkblue")
    plt.stairs(countsAll[1], bins, label="t=0.002 (sim)", color="darkgreen")
    plt.stairs(countsAll[2], bins, label="t=0.005 (sim)", color="darkred")
    plt.plot(positions, np.array(concs1), label = "t=0.001 (theory)", color="dodgerblue")
    plt.plot(positions, np.array(concs2), label = "t=0.002 (theory)",color="lime")
    plt.plot(positions, np.array(concs3), label = "t=0.005 (theory)",color="red")
    plt.xlabel("Distance from Center")
    plt.ylabel("Concentration")
    plt.title("Concentric Spheres: Concentration vs. Position Graph Comparing Simulation and Theory")
    plt.legend()
    plt.show()
if __name__ == "__main__":
    main()