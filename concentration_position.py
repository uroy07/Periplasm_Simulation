import numpy as np
import matplotlib.pyplot as plt
from diffusion_sphere import sphere_over, sphere
from diffusion_nested_spheres import sphere_shell
from diffusion_cylinder_pcb import cylinder
from diffusion_nested_cylinders import cylinder_shell

steps = 1000
N = 1000
distances = [[0 for j in range(N)] for i in range(steps + 1)]

#sphere concentration vs. position graph
for i in range(N):
    positions1 = sphere_over(steps, 1, 0.001, 0.8)

    for j in range(steps + 1):
        distances[j][i] = np.sqrt(positions1[0][0][j] ** 2 + positions1[0][1][j] ** 2 + positions1[0][2][j] ** 2)

counts, bins = np.histogram(distances[1], bins=100, range=(0, 0.8))
counts1, bins = np.histogram(distances[2], bins=100, range=(0, 0.8))
counts2, bins = np. histogram(distances[3], bins=100, range=(0, 0.8))
countsAll = [counts, counts1, counts2]

for time in range(3):
    for mols in range(len(countsAll[time])):
        vol = 4 / 3 * np.pi * (bins[mols+1] ** 3 - bins[mols] ** 3)
        countsAll[time][mols] /= vol

plt.stairs(countsAll[0], bins, label="t=0.001")
plt.stairs(countsAll[1], bins, label="t=0.002")
plt.stairs(countsAll[2], bins, label="t=0.003")
plt.title("Concentration vs. Position Sphere Overshoot")
plt.xlabel("R")
plt.ylabel("Concentration")
plt.legend()
plt.show()
plt.close()

#sphere concentration vs. position incident
for i in range(N):
    positions1 = sphere(steps, 1, 0.001, 0.8)

    for j in range(steps + 1):
        distances[j][i] = np.sqrt(positions1[0][0][j] ** 2 + positions1[0][1][j] ** 2 + positions1[0][2][j] ** 2)

counts, bins = np.histogram(distances[1], bins=100, range=(0, 0.8))
counts1, bins = np.histogram(distances[2], bins=100, range=(0, 0.8))
counts2, bins = np. histogram(distances[3], bins=100, range=(0, 0.8))
countsAll = [counts, counts1, counts2]

for time in range(3):
    for mols in range(len(countsAll[time])):
        vol = 4 / 3 * np.pi * (bins[mols+1] ** 3 - bins[mols] ** 3)
        countsAll[time][mols] /= vol

plt.stairs(countsAll[0], bins, label="t=0.001")
plt.stairs(countsAll[1], bins, label="t=0.002")
plt.stairs(countsAll[2], bins, label="t=0.003")
plt.title("Concentration vs. Position Sphere Based on Incident Vector")
plt.xlabel("R")
plt.ylabel("Concentration")
plt.legend()
plt.show()
plt.close()

#nested spheres concentration vs. position graphs
rho = 0.775
phi = np.random.uniform(high=np.pi, size=N)
theta = np.random.uniform(high=2*np.pi, size=N)

for i in range(N):
    x = rho * np.cos(theta[i]) * np.sin(phi[i])
    y = rho * np.sin(theta[i]) * np.sin(phi[i])
    z = rho * np.cos(phi[i])
    
    positions1 = sphere_shell(x, y, z, steps, 0.5, 0.0001, rho, 0.8)

    for j in range(steps + 1):
        distances[j][i] = np.sqrt(positions1[j][0] ** 2 + positions1[j][1] ** 2 + positions1[j][2] ** 2)

counts, bins = np.histogram(distances[1], bins=100, range=(rho, 0.8))
counts1, bins = np.histogram(distances[2], bins=100, range=(rho, 0.8))
counts2, bins = np. histogram(distances[3], bins=100, range=(rho, 0.8))
countsAll = [counts, counts1, counts2]

for time in range(3):
    for mols in range(len(countsAll[time])):
        vol = 4 / 3 * np.pi * (bins[mols+1] ** 3 - bins[mols] ** 3)
        countsAll[time][mols] /= vol

plt.stairs(countsAll[0], bins, label="t=0.0001")
plt.stairs(countsAll[1], bins, label="t=0.0002")
plt.stairs(countsAll[2], bins, label="t=0.0003")
plt.title("Concentration vs. Position in Nested Spheres with Uniform Initial Condition")
plt.xlabel("R")
plt.ylabel("Concentration")
plt.legend()
plt.show()
plt.close()

#nested spheres concentration vs. position graphs for same starting point
for i in range(N):
    x = np.sqrt(rho)
    y = 0
    z = 0
    
    positions1 = sphere_shell(x, y, z, steps, 0.5, 0.0001, rho, 0.8)

    for j in range(steps + 1):
        distances[j][i] = np.sqrt(positions1[j][0] ** 2 + positions1[j][1] ** 2 + positions1[j][2] ** 2)

counts, bins = np.histogram(distances[1], bins=10, range=(rho, 0.8))
counts1, bins = np.histogram(distances[2], bins=10, range=(rho, 0.8))
counts2, bins = np. histogram(distances[3], bins=10, range=(rho, 0.8))
countsAll = [counts, counts1, counts2]

for time in range(3):
    for mols in range(len(countsAll[time])):
        vol = 4 / 3 * np.pi * (bins[mols+1] ** 3 - bins[mols] ** 3)
        countsAll[time][mols] /= vol

plt.stairs(countsAll[0], bins, label="t=0.0001")
plt.stairs(countsAll[1], bins, label="t=0.0002")
plt.stairs(countsAll[2], bins, label="t=0.0003")
plt.title("Concentration vs. Position in Nested Spheres with Singular Initial Condition")
plt.xlabel("R")
plt.ylabel("Concentration")
plt.legend()
plt.show()
plt.close()

#cylinder concentration vs. position graphs
length = 2

for i in range(N):
    positions1 = cylinder(0, 0, length / 2, steps, 1, 0.001, 0.5, length)

    for j in range(steps + 1):
        distances[j][i] = np.sqrt(positions1[0][j] ** 2 + positions1[1][j] ** 2)

counts, bins = np.histogram(distances[1], bins=10, range=(0, 0.5))
counts1, bins = np.histogram(distances[5], bins=10, range=(0, 0.5))
counts2, bins = np. histogram(distances[20], bins=10, range=(0, 0.5))
countsAll = [counts, counts1, counts2]

for time in range(3):
    for mols in range(len(countsAll[time])):
        vol = length * np.pi * (bins[mols+1] ** 2 - bins[mols] ** 2)
        countsAll[time][mols] /= vol

plt.stairs(countsAll[0], bins, label="t=0.001")
plt.stairs(countsAll[1], bins, label="t=0.005")
plt.stairs(countsAll[2], bins, label="t=0.02")
plt.title("Concentration vs. Position in Cylinder with Uniform Initial Condition")
plt.xlabel("R")
plt.ylabel("Concentration")
plt.legend()
plt.show()
plt.close()

#nested cylinder concentration graph
r = 0.4

for i in range(N):
    x = r * np.cos(theta[i])
    y = r * np.sin(theta[i])
    z = np.random.uniform(high=length)

    positions1 = cylinder_shell(0, 0, length/2, steps, 0.5, 0.001, r, 0.5, length)
    for j in range(steps + 1):
        distances[j][i] = np.sqrt(positions1[0][j] ** 2 + positions1[1][j] ** 2)
    
counts, bins = np.histogram(distances[1], bins=10, range=(0.4, 0.5))
counts1, bins = np.histogram(distances[2], bins=10, range=(0.4, 0.5))
counts2, bins = np. histogram(distances[3], bins=10, range=(0.4, 0.5))
countsAll = [counts, counts1, counts2]

for time in range(3):
    for mols in range(len(countsAll[time])):
        vol = length * np.pi * (bins[mols+1] ** 2 - bins[mols] ** 2)
        countsAll[time][mols] /= vol

plt.stairs(countsAll[0], bins, label="t=0.001")
plt.stairs(countsAll[1], bins, label="t=0.005")
plt.stairs(countsAll[2], bins, label="t=0.02")
plt.title("Concentration vs. Position in Cylindrical Shell with Uniform Initial Condition")
plt.xlabel("R")
plt.ylabel("Concentration")
plt.legend()
plt.show()
plt.close()