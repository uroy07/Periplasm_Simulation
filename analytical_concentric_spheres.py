import numpy as np
import matplotlib.pyplot as plt
from diffusion_nested_spheres import sphere_shell, cspheres_calc_conc, newton_raphson
                                   
def main():
    #initializing parameters
    M = 100
    radius_inner = 0.45
    radius_outer = 0.5
    timestep = 0.000001
    N = 1000
    D = 0.7
    steps = 1000
    numbins = 100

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
        conc_t1 = cspheres_calc_conc(timestep, N, radius_inner, radius_outer, radius_inner, radius_inner + i * 0.0001, D, alphas)
        conc_t2 = cspheres_calc_conc(timestep * 2, N, radius_inner, radius_outer, radius_inner, radius_inner + i * 0.0001, D, alphas)
        conc_t3 = cspheres_calc_conc(timestep * 5, N, radius_inner, radius_outer, radius_inner, radius_inner + i * 0.0001, D, alphas)
        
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

    plt.stairs(countsAll[0], bins, label=f"t={timestep} s (sim)", color="darkblue")
    plt.stairs(countsAll[1], bins, label=f"t={timestep * 2} s (sim)", color="darkgreen")
    plt.stairs(countsAll[2], bins, label="t=5e-06 s (sim)", color="darkred")
    plt.plot(positions, np.array(concs1), label =f"t={timestep} s (theory)", color="dodgerblue")
    plt.plot(positions, np.array(concs2), label =f"t={timestep * 2} s (theory)",color="lime")
    plt.plot(positions, np.array(concs3), label ="t=5e-06 s (theory)",color="red")
    plt.xlabel("Distance from Center (um)")
    plt.ylabel("Concentration (copies/um^3)")
    #plt.title("Concentric Spheres: Concentration vs. Position Graph Comparing Simulation and Theory")
    plt.legend()
    plt.show()
if __name__ == "__main__":
    main()