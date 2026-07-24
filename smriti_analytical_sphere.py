import numpy as np
import matplotlib.pyplot as plt
from diffusion_sphere import sphere_over, sphere

# Newton-Raphson function for finding roots of tan(x) = x
def newton_raphson(x0, tol=1e-8, max_iter=100):
    x = x0
    for i in range(max_iter):
        fx = np.tan(x) - x
        dfx = 1 / np.cos(x) ** 2 - 1
        if dfx == 0:
            return None
        x_new = x - fx / dfx
        if abs(x_new - x) < tol:
            return x_new
        x = x_new
    return None

# Function to calculate the sum of terms for v(r, t) using the provided formula
def calculate_v_sum(t, N, R, r, D, alphas):
    v_sum = 0
    if r == 0:
        return v_sum  # Avoid division by zero at the center
    for alpha in alphas:
        term = (N / (2 * np.pi * R * r)) * ((alpha ** 2 + 1) / (alpha ** 2)) * np.sin(r * (alpha/R)) * alpha/R * np.exp(-D * (alpha/R)**2 * t)
        v_sum += term
     
    return v_sum + 3 * N / (4 * np.pi * R**3)

# Generate the first M unique roots of tan(x) = x using the Newton-Raphson method
M=100
initial_guesses = [(n + 0.499999) * np.pi for n in range(1, M+1)]
alphas = []

for guess in initial_guesses:
    root = newton_raphson(guess)
    # Append only unique positive roots
    if root is not None and root > 0 and (len(alphas) == 0 or abs(root - alphas[-1]) > 1e-8):
        alphas.append(root)
    
#constants
radius = 0.8
timestep = 0.001
N = 1000
D = 2

concs1 = []
concs2 = []
concs3 = []
positions = []

#finding conc vs. position for three timepoints using the analytical solution
i=0
while i * 0.001 <= radius:
    conc_t1 = calculate_v_sum(timestep * 1, N, radius, i * 0.001, D, alphas)
    conc_t2 = calculate_v_sum(timestep * 2, N, radius, i * 0.001, D, alphas)
    conc_t3 = calculate_v_sum(timestep * 5, N, radius, i * 0.001, D, alphas)
    
    concs1.append(conc_t1)
    concs2.append(conc_t2)
    concs3.append(conc_t3)
    positions.append(i * 0.001)
    i += 1

#finding conc vs. position for three timepoints using the stochastic models
steps = 1000
numbins = 25

#sphere concentration graph based on incident vector
distances1 = [[0 for j in range(N)] for i in range(steps + 1)]
for i in range(N):
    positions1 = sphere(steps, D, timestep, radius)

    for j in range(steps + 1):
        distances1[j][i] = np.sqrt(positions1[0][0][j] ** 2 + positions1[0][1][j] ** 2 + positions1[0][2][j] ** 2)

counts4, bins1 = np.histogram(distances1[1], bins=numbins, range=(0, radius))
counts5, bins1 = np.histogram(distances1[2], bins=numbins, range=(0, radius))
counts6, bins1 = np. histogram(distances1[5], bins=numbins, range=(0, radius))
countsAll1 = [counts4, counts5, counts6]

for time in range(3):
    for mols in range(len(countsAll1[time])):
        vol = 4 / 3 * np.pi * (bins1[mols+1] ** 3 - bins1[mols] ** 3)
        countsAll1[time][mols] /= vol

#sphere concentration graph based on overshoot
distances2 = [[0 for j in range(N)] for i in range(steps + 1)]
for i in range(N):
    positions2 = sphere_over(steps, D, timestep, radius)

    for j in range(steps + 1):
        distances2[j][i] = np.sqrt(positions2[0][0][j] ** 2 + positions2[0][1][j] ** 2 + positions2[0][2][j] ** 2)

counts, bins2 = np.histogram(distances2[1], bins=numbins, range=(0, radius))
counts1, bins2 = np.histogram(distances2[2], bins=numbins, range=(0, radius))
counts2, bins2 = np.histogram(distances2[5], bins=numbins, range=(0, radius))
countsAll2 = [counts, counts1, counts2]

for time in range(3):
    for mols in range(len(countsAll2[time])):
        vol = 4 / 3 * np.pi * (bins2[mols+1] ** 3 - bins2[mols] ** 3)
        countsAll2[time][mols] /= vol

plt.stairs(countsAll1[0], bins1, label="t=0.001 (sim, incident)", color="darkblue")
plt.stairs(countsAll1[1], bins1, label="t=0.002 (sim, incident)", color="darkgreen")
plt.stairs(countsAll1[2], bins1, label="t=0.005 (sim, incident)", color="darkred")
plt.plot(positions, concs1, label = "t=0.001 (theory)", color="dodgerblue")
plt.plot(positions, concs2, label = "t=0.002 (theory)",color="lime")
plt.plot(positions, concs3, label = "t=0.005 (theory)",color="red")
plt.xlabel("Distance from Center")
plt.ylabel("Concentration")
plt.title("Concentration vs. Position Comparting Simulation to Theory in Sphere with Incident Condition")
plt.legend()
plt.show()

plt.stairs(countsAll2[0], bins2, label = "t=0.001 (sim, overshoot)", color="darkblue")
plt.stairs(countsAll2[1], bins2, label = "t=0.002 (sim, overshoot)", color="darkgreen")
plt.stairs(countsAll2[2], bins2, label = "t=0.005 (sim, overshoot)", color="darkred")
plt.plot(positions, concs1, label = "t=0.001 (theory)", color="dodgerblue")
plt.plot(positions, concs2, label = "t=0.002 (theory)",color="lime")
plt.plot(positions, concs3, label = "t=0.005 (theory)",color="red")
plt.xlabel("Distance from Center")
plt.ylabel("Concentration")
plt.title("Concentration vs. Position Comparting Simulation to Theory in Sphere with Overshoot Condition")
plt.legend()
plt.show()