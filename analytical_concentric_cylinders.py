import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j0, j1, jn, y0, y1, yn
from diffusion_nested_cylinders import cylinder_shell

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

#finding concentration at a specific time and position
def conc(t, N, R1, R2, r, rprime, D, alphas):
    conc = 0
    for alpha in alphas:
        F_alpha = alpha ** 4 * (j1(R1 * alpha) ** 2 - j1(R2 * alpha) ** 2)
        C0_r = alpha * (j0(r * alpha) * y1(R1 * alpha) - y0(r * alpha) * j1(R1 * alpha)) 
        C0_rprime = alpha * (j0(rprime * alpha) * y1(R1 * alpha) - y0(rprime * alpha) * j1(R1 * alpha))
        term = N / 2 * np.pi / 4 * 1 / F_alpha * alpha ** 4 * j1(R2 * alpha) ** 2 * C0_r * C0_rprime * np.exp(-D * alpha ** 2 * t)
        conc += term

    return conc + N / 2 / (np.pi * (R2 ** 2 - R1 ** 2))

def main():
    #initializing parameters
    radius_inner = 0.8
    radius_outer = 1
    timestep = 0.001
    N = 1000
    D = 0.5
    length = 2
    steps = 1000
    numbins = 25

    #initial guesses for alphas
    x = np.linspace(0.1, 500, num = 100000)
    y = j1(radius_inner * x) * y1(radius_outer * x) - j1(radius_outer * x) * y1(radius_inner * x)
    indices = np.where(np.diff(np.sign(y)))[0]
    print(x[indices])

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
    while(radius_inner + i * 0.001 <= radius_outer):
        conc_t1 = conc(timestep, N, radius_inner, radius_outer, radius_inner + i * 0.001, radius_inner, D, alphas)
        conc_t2 = conc(timestep * 2, N, radius_inner, radius_outer, radius_inner + i * 0.001, radius_inner, D, alphas)
        conc_t3 = conc(timestep * 5, N, radius_inner, radius_outer, radius_inner + i * 0.001, radius_inner, D, alphas)
        
        concs1.append(conc_t1)
        concs2.append(conc_t2)
        concs3.append(conc_t3)
        positions.append(radius_inner + i * timestep)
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
            vol = length * np.pi * (bins[mols + 1] ** 2 - bins[mols] ** 2)
            countsAll[time][mols] /= vol

    plt.stairs(countsAll[0], bins, label="t=0.001", color="darkblue")
    plt.stairs(countsAll[1], bins, label="t=0.002", color="darkgreen")
    plt.stairs(countsAll[2], bins, label="t=0.005", color="darkred")

    plt.plot(positions, concs1, label = "t=0.001 (theory)", color="dodgerblue")
    plt.plot(positions, concs2, label = "t=0.002 (theory)",color="lime")
    plt.plot(positions, concs3, label = "t=0.005 (theory)",color="red")
    plt.title("Concentration vs. Position in Concentric Cylinders with Uniform Initial Condition")
    plt.xlabel("Distance from Center")
    plt.ylabel("Concentration")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()