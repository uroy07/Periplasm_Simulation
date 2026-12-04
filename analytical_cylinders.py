from scipy.special import j0, j1, jn_zeros
import numpy as np
from diffusion_cylinder_pcb import cylinder
from diffusion_cylinder_incident_corrected import cyl_calc_conc
import matplotlib.pyplot as plt

def main():
    #initializing parameters
    radius = 0.5
    timestep = 0.00001
    N = 1000
    D = 0.7
    length = 3
    steps = 1000
    numbins = 100
    
    #finding values for alpha * R
    alphas = jn_zeros(1, 100)
    
    #finding concentrations for three timepoints using the analytical solution
    concs1 = []
    concs2 = []
    concs3 = []
    positions = []
   
    i=0
    while(i * 0.001 < radius):
        conc_t1 = cyl_calc_conc(timestep * 100, N, radius, 0, i * 0.001, D, alphas)
        conc_t2 = cyl_calc_conc(timestep * 200, N, radius, 0, i * 0.001, D, alphas)
        conc_t3 = cyl_calc_conc(timestep * 500, N, radius, 0, i * 0.001, D, alphas)
        
        concs1.append(conc_t1)
        concs2.append(conc_t2)
        concs3.append(conc_t3)
        positions.append(i * 0.001)
        i += 1
    
    #finding concentrations at three timepoints using the simulation
    distances = [[0 for j in range(N)] for i in range(steps + 1)]

    for i in range(N):
        positions1 = cylinder(0, 0, length/2, steps, D, timestep, radius, length)

        for j in range(steps + 1):
            distances[j][i] = np.sqrt(positions1[0][j] ** 2 + positions1[1][j] ** 2)

    counts, bins = np.histogram(distances[100], bins=numbins, range=(0, radius))
    counts1, bins = np.histogram(distances[200], bins=numbins, range=(0, radius))
    counts2, bins = np. histogram(distances[500], bins=numbins, range=(0, radius))
    countsAll = [counts, counts1, counts2]

    for time in range(3):
        for mols in range(len(countsAll[time])):
            vol = np.pi * (bins[mols+1] ** 2 - bins[mols] ** 2)
            countsAll[time][mols] /= vol

    plt.stairs(countsAll[0], bins, label=f"t={timestep} s (sim)", color="darkblue")
    plt.stairs(countsAll[1], bins, label=f"t={timestep * 2} s (sim)", color="darkgreen")
    plt.stairs(countsAll[2], bins, label=f"t={timestep * 5} s (sim)", color="darkred")
    plt.plot(positions, concs1, label = f"t={timestep} s (theory)", color="dodgerblue")
    plt.plot(positions, concs2, label = f"t={timestep * 2} s (theory)",color="lime")
    plt.plot(positions, concs3, label = f"t={timestep * 5} s (theory)",color="red")
    plt.title("Concentration vs. Position in Cylinder (Overshoot)")
    plt.xlabel("Distance from Center (um)")
    plt.ylabel("Concentration (copies/um^3)")
    plt.legend()
    plt.show()
    
    
if __name__ == "__main__":
    main()