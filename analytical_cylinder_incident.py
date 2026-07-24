from scipy.special import j0, j1, jn_zeros
import numpy as np
from diffusion_cylinder_incident import cylinder_incident
import matplotlib.pyplot as plt

#finding concentration at a specific time and position
def conc(t, N, R, r0, r, D, alphas):
    conc = 0

    for alpha in alphas:
        term = (N / 2 / (np.pi * R ** 2)) * (np.exp(-D * (alpha/R) ** 2 * t) * j0(r * alpha / R) * j0(r0 * alpha / R) / (j0(alpha) ** 2 + j1(alpha) ** 2))
        conc += term

    return conc + N / 2 / (np.pi * R ** 2)


def main():
    #initializing parameters
    radius = 0.8
    timestep = 0.001
    N = 1000
    D = 2
    length = 2
    steps = 1000
    numbins = 25
    
    #finding values for alpha * R
    alphas = jn_zeros(1, 100)
    
    #finding concentrations for three timepoints using the analytical solution
    concs1 = []
    concs2 = []
    concs3 = []
    positions = []
   
    i=0
    while(i * 0.001 <= radius):
        conc_t1 = conc(timestep, N, radius, 0, i * 0.001, D, alphas)
        conc_t2 = conc(timestep * 2, N, radius, 0, i * 0.001, D, alphas)
        conc_t3 = conc(timestep * 5, N, radius, 0, i * 0.001, D, alphas)
        
        concs1.append(conc_t1)
        concs2.append(conc_t2)
        concs3.append(conc_t3)
        positions.append(i * 0.001)
        i += 1
    
    #finding concentrations at three points using the simulation
    distances = [[0 for j in range(N)] for i in range(steps + 1)]

    for i in range(N):
        positions1 = cylinder_incident(0, 0, length/2, steps, D, timestep, radius, length)

        for j in range(steps + 1):
            distances[j][i] = np.sqrt(positions1[0][j] ** 2 + positions1[1][j] ** 2)

    counts, bins = np.histogram(distances[1], bins=numbins, range=(0, radius))
    counts1, bins = np.histogram(distances[2], bins=numbins, range=(0, radius))
    counts2, bins = np. histogram(distances[5], bins=numbins, range=(0, radius))
    countsAll = [counts, counts1, counts2]

    for time in range(3):
        for mols in range(len(countsAll[time])):
            vol = length * np.pi * (bins[mols+1] ** 2 - bins[mols] ** 2)
            countsAll[time][mols] /= vol

    #note: only matches when N/2 is inputed into the analytical solution
    plt.stairs(countsAll[0], bins, label="t=0.001 (sim)", color="darkblue")
    plt.stairs(countsAll[1], bins, label="t=0.002 (sim)", color="darkgreen")
    plt.stairs(countsAll[2], bins, label="t=0.005 (sim)", color="darkred")
    plt.plot(positions, concs1, label = "t=0.001 (theory)", color="dodgerblue")
    plt.plot(positions, concs2, label = "t=0.002 (theory)",color="lime")
    plt.plot(positions, concs3, label = "t=0.005 (theory)",color="red")
    plt.title("Concentration vs. Position in Cylinder (Incident)")
    plt.xlabel("Distance from Center")
    plt.ylabel("Concentration")
    plt.legend()
    plt.show()
    
    
if __name__ == "__main__":
    main()