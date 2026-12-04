import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j0, j1, jn, y0, y1, yn
from diffusion_nested_cylinders import cylinder_shell, newton_raphson, ccylinders_calc_conc

def main():
    #initializing parameters
    radius_inner = 0.45
    radius_outer = 0.5
    timestep = 0.000001
    N = 1000
    D = 0.7
    length = 3
    steps = 1000
    numbins = 100

    #initial guesses for alphas
    x = np.linspace(0.1, 15800, num = 100000)
    y = j1(radius_inner * x) * y1(radius_outer * x) - j1(radius_outer * x) * y1(radius_inner * x)
    indices = np.where(np.diff(np.sign(y)))[0]

    alphas = []

    for guess in x[indices]:
        root = newton_raphson(guess, radius_inner, radius_outer)

        #Append only unique positive roots
        if root is not None and root > 0 and (len(alphas) == 0 or abs(root - alphas[-1]) > 1e-8):
            alphas.append(root)


    #finding concentrations for three different timepoints, throughout the space between the cylinders
    concs1 = []
    concs2 = []
    concs3 = []
    positions = []
   
    i=0
    while(radius_inner + i * 0.0001 <= radius_outer):
        conc_t1 = ccylinders_calc_conc(timestep * 1, N, D, radius_inner, radius_outer, radius_inner + i * 0.0001, radius_inner, alphas)
        conc_t2 = ccylinders_calc_conc(timestep * 2, N, D, radius_inner, radius_outer, radius_inner + i * 0.0001, radius_inner, alphas)
        conc_t3 = ccylinders_calc_conc(timestep * 5, N, D, radius_inner, radius_outer, radius_inner + i * 0.0001, radius_inner, alphas)
        
        concs1.append(conc_t1)
        concs2.append(conc_t2)
        concs3.append(conc_t3)
        positions.append(radius_inner + i * 0.0001)
        i += 1
    
    #finding concentration vs. position using the simulation
    distances = [[0 for j in range(N)] for i in range(steps + 1)]
    
    #sampling theta from a uniform distribution so that initial positions are uniformly distributed around inner cylinder
    theta = np.random.uniform(high=2*np.pi, size=N)
    
    for i in range(N):
        x = radius_inner * np.cos(theta[i])
        y = radius_inner * np.sin(theta[i])
        z = np.random.uniform(high=length)

        positions1 = cylinder_shell(x, y, z, steps, D, timestep, radius_inner, radius_outer, length)
        for j in range(steps + 1):
            distances[j][i] = np.sqrt(positions1[0][j] ** 2 + positions1[1][j] ** 2)
    
    counts, bins = np.histogram(distances[1], bins=numbins, range=(radius_inner, radius_outer))
    counts1, bins = np.histogram(distances[2], bins=numbins, range=(radius_inner, radius_outer))
    counts2, bins = np. histogram(distances[5], bins=numbins, range=(radius_inner, radius_outer))
    countsAll = [counts, counts1, counts2]

    for time in range(3):
        for mols in range(len(countsAll[time])):
            vol = np.pi * (bins[mols + 1] ** 2 - bins[mols] ** 2)
            countsAll[time][mols] /= vol

    plt.stairs(countsAll[0], bins, label=f"t={timestep} s (sim)", color="darkblue")
    plt.stairs(countsAll[1], bins, label=f"t={timestep * 2} s (sim)", color="darkgreen")
    plt.stairs(countsAll[2], bins, label="t=5e-06 s (sim)", color="darkred")
    plt.plot(positions, concs1, label =f"t={timestep} s (theory)", color="dodgerblue")
    plt.plot(positions, concs2, label =f"t={timestep * 2} s (theory)",color="lime")
    plt.plot(positions, concs3, label ="t=5e-06 s (theory)",color="red")
    #plt.title("Concentration vs. Position in Concentric Circles with Uniform Initial Condition")
    plt.xlabel("Distance from Center (um)")
    plt.ylabel("Concentration (copies/um^2)")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()