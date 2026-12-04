import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson

#reflecting incident vector condition
def sphere(nSteps, D, dt, R):
    #initializing positions and time
    positions = [[0.48], [0], [0]]
    times =[0]
    
    for num in range(nSteps):
        #tracking times
        times.append(times[num] + dt)

        #current position
        xi = positions[0][num]
        yi = positions[1][num]
        zi = positions[2][num]

        #finding next position
        xNew = xi + np.sqrt(2 * D * dt) * np.random.randn()
        yNew = yi + np.sqrt(2 * D * dt) * np.random.randn()
        zNew = zi + np.sqrt(2 * D * dt) * np.random.randn()

        #reflecting incoming vector at intersection with sphere if the new position is on or beyond the sphere
        while(np.sqrt(xNew ** 2 + yNew ** 2 + zNew ** 2) >= R):
            vector = [xNew - xi,
                      yNew - yi,
                      zNew - zi]
            
            c = xi ** 2 + yi ** 2 + zi ** 2 - R ** 2
            b = 2 * (xi * vector[0] + yi * vector[1] + zi * vector[2])
            a = (vector[0] ** 2 + vector[1] ** 2 + vector[2] ** 2)

            t1 = (- b + np.sqrt(b **2 - 4 * a * c)) / (2 * a)
            t2 = (- b - np.sqrt(b **2 - 4 * a * c)) / (2 * a)

            point = [0,0,0]

            point2 = [xi + t1 * vector[0], 
                       yi + t1 * vector[1],
                       zi + t1 * vector[2]]
            point3 = [xi + t2 * vector[0], 
                       yi + t2 * vector[1],
                       zi + t2 * vector[2]]
            
            r2 = (xNew - point2[0]) ** 2 + (yNew - point2[1]) ** 2 + (zNew - point2[2]) ** 2
            r3 = (xNew - point3[0]) ** 2 + (yNew - point3[1]) ** 2 + (zNew - point3[2]) ** 2
            
            if(r2 <= r3):
                point = point2
                vector = [point2[0] - xi, point2[1] - yi, point2[2] - zi]
            else:
                point = point3
                vector = [point3[0] - xi, point3[1] - yi, point3[2] - zi]

            vectorN = [2 * point[0], 2 * point[1], 2 * point[2]]
            vectorN_mag = np.sqrt(vectorN[0] ** 2 + vectorN[1] ** 2 + vectorN[2] ** 2)

            projN = ((vector[0] * vectorN[0] + vector[1] * vectorN[1] + vector[2] * vectorN[2]) / (vectorN_mag ** 2))* np.array(vectorN)
            
            vectorNew = vector - 2 * projN

            pointFinal = [vectorNew[0] + point[0], vectorNew[1] + point[1], vectorNew[2] + point[2]]

            xi, yi, zi = point
            xNew, yNew, zNew = pointFinal[0], pointFinal[1], pointFinal[2]

        #adding new position to trajectory
        positions[0].append(xNew)
        positions[1].append(yNew)
        positions[2].append(zNew)

    return [positions, times]

#reflecting overshoot condition
def sphere_over(x, y, z, nSteps, D, dt, R):
    #initializing position and time
    positions = [[x], [y], [z]]
    times =[0]
    xNew, yNew, zNew = x, y, z
    
    for num in range(nSteps):
        #tracking time
        times.append(times[num] + dt)

        #finding next position
        xNew += np.sqrt(2 * D * dt) * np.random.randn()
        yNew += np.sqrt(2 * D * dt) * np.random.randn()
        zNew += np.sqrt(2 * D * dt) * np.random.randn()
        
        #magnitude of the next position
        magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + zNew ** 2)
        
        #reflecting the overshoot in comparison to the sphere boundary
        while(magnitudeNew > R):
            d = magnitudeNew - R
            unitNew = [xNew / magnitudeNew, yNew / magnitudeNew, zNew / magnitudeNew]
            xNew, yNew, zNew = [xNew - 2 * d * unitNew[0],
                      yNew - 2 * d * unitNew[1],
                      zNew - 2 * d * unitNew[2]]
            
            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + zNew ** 2)
            
        #adding new position to trajectory
        positions[0].append(xNew)
        positions[1].append(yNew)
        positions[2].append(zNew)
        
    return [positions, times]

#finding roots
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

#calculates the concentration at a specific time and position
def sphere_calc_conc(t, N, R, r, D, alphas):
    v_sum = 0
    if r == 0:
        return v_sum  # Avoid division by zero at the center
    for alpha in alphas:
        term = (N / (2 * np.pi * R * r)) * ((alpha ** 2 + 1) / (alpha ** 2)) * np.sin(r * (alpha/R)) * alpha/R * np.exp(-D * (alpha/R)**2 * t)
        v_sum += term
     
    return v_sum + 3 * N / (4 * np.pi * R**3)

#calculates rmsd at a specific time
def sphere_rmsd_analytical(t, N, D, R, r_values, alphas):
    v_r_t = np.array([sphere_calc_conc(t, N, R, r, D, alphas) for r in r_values])
    
    r_squared_v = r_values ** 4 * v_r_t
    r_v = r_values ** 2 * v_r_t

    num = simpson(r_squared_v, r_values)
    den = simpson(r_v, r_values)

    print("Analytical RMSD at Time " + str(t) + " has been calculated.")
    if num/den >= 0:
        return np.sqrt(num/den)
    
    return None

def nerdss_traj(N, filepath):
    positions = [[[0],[0],[0]] for _ in range(N)]
    #x_vals, y_vals, z_vals = [], [], []

    with open(filepath, "r") as f:
        lines = f.readlines()

    n_lines = len(lines)
    i = 0 
    while i < n_lines:
        
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        n_atoms = int(line)     # frame header: exact count, safe in your case
        i += 2                  # skip count line + "iteration: N" comment line

        tracker = 0
        for a in range(n_atoms):
            parts = lines[i].split()
            print(parts)
            if(i % 2 == 0):
                positions[tracker][0].append(float(parts[1]))
                positions[tracker][1].append(float(parts[2]))
                positions[tracker][2].append(float(parts[3]))
                tracker += 1
            i += 1

    return positions

def main():
    #finding RMSD at each timepoint
    steps = 10000
    N = 1000
    R = 0.5
    D = 0.7
    dt = 0.000001

    rmsd = [0] * (steps + 1)
    rmsd1 = [0] * (steps + 1)

    for i in range(N):
        positions = sphere(steps, D, dt, R) #trajectories when reflection is based on the incident vector
        print("Particle number " + str(i + 1) + " of " + str(N) + " has been simulated using the incident vector.")
        positions1 = sphere_over(0.48, 0, 0, steps, D, dt, R) #trajectories when reflection is based on the overshoot
        print("Particle number " + str(i + 1) + " of " + str(N) + " has been simulated using the overshoot.")

        for j in range(steps + 1):
            #finding sum of square displacements 
            rmsd[j] += positions[0][0][j] ** 2 + positions[0][1][j] ** 2 + positions[0][2][j] ** 2
            rmsd1[j] += positions1[0][0][j] ** 2 + positions1[0][1][j] ** 2 + positions1[0][2][j] ** 2

    #finding RMSD by dividing sum of square displacments by N
    for i in range(steps + 1):
        rmsd[i] = np.sqrt(rmsd[i]/N)
        rmsd1[i] = np.sqrt(rmsd1[i]/N)

    #finding analytical rmsd

    M=100
    initial_guesses = [(n + 0.499999) * np.pi for n in range(1, M+1)]
    alphas = []

    for guess in initial_guesses:
        root = newton_raphson(guess)
        
        if root is not None and root > 0 and (len(alphas) == 0 or abs(root - alphas[-1]) > 1e-8):
            alphas.append(root)
    
    r_values = np.linspace(0, R, 500)
    rmsd_an = [sphere_rmsd_analytical(t, N, D, R, r_values, alphas) for t in positions[1]]

    #find rmsd from nerdss
    nerdss_pos = nerdss_traj(N, "/Users/urna/Simulations/08142026/2_final/DATA/trajectory.xyz")
    print(nerdss_pos)
    rmsd_nerdss = [0] * (steps + 1)
    for i in range(N):
        for j in range(steps + 1):
            rmsd_nerdss[j] += (nerdss_pos[i][0][j]/1000) ** 2 + (nerdss_pos[i][1][j]/1000) ** 2 + (nerdss_pos[i][2][j]/1000) ** 2

    for i in range(steps + 1):
        rmsd_nerdss[i] = np.sqrt(rmsd_nerdss[i]/N)

    #plotting RMSD vs. time
    
    plt.plot(positions[1], rmsd_an, label = "Theory")
    plt.plot(positions[1], rmsd, label = "Incident")
    plt.plot(positions1[1], rmsd1, label = "Overshoot")
    plt.plot(positions[1], rmsd_nerdss, label = "NERDSS")
    plt.xlabel("Time (s)")
    plt.ylabel("RMSRD (um)")
    plt.title("Timestep: " + str(dt) + ", D: " + str(D) + ", R: " + str(R) + ", Steps: " + str(steps) + ", N: " + str(N))
    plt.legend()
    plt.show()

    """
    #creating a 3d spherical mesh
    theta = np.linspace(0, 2 * np.pi, 100)      
    phi = np.linspace(0, np.pi, 50)

    phi, theta = np.meshgrid(phi, theta)
    x = R * np.cos(theta) * np.sin(phi)
    y = R * np.sin(theta) * np.sin(phi)
    z = R * np.cos(phi)

    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_wireframe(x, y, z, color='gray', linewidth=0.5)

    ax.set_box_aspect([1,1,1])
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')

    #plotting a single particle trajectory for incident condition
    ax.plot(
        positions[0][0],
        positions[0][1],
        positions[0][2]
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Trajectory of Single Particle (Incident)")
    plt.show()

    #creating a 3d spherical mesh
    theta = np.linspace(0, 2 * np.pi, 100)      
    phi = np.linspace(0, np.pi, 50)

    phi, theta = np.meshgrid(phi, theta)
    x = R * np.cos(theta) * np.sin(phi)
    y = R * np.sin(theta) * np.sin(phi)
    z = R * np.cos(phi)

    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_wireframe(x, y, z, color='gray', linewidth=0.5)

    ax.set_box_aspect([1,1,1])
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')

    #plotting a single particle trajectory for overshoot condition
    
    ax.plot(
        positions1[0][0],
        positions1[0][1],
        positions1[0][2]
    )
    positions2 = sphere_over(0, 0.48, 0, steps, D, dt, R)
    positions3 = sphere_over(0, 0, 0.48, steps, D, dt, R)
    positions4 = sphere_over(0, 0, 0, steps, D, dt, R)

    ax.plot(
        positions2[0][0],
        positions2[0][1],
        positions2[0][2]
    )
    ax.plot(
        positions3[0][0],
        positions3[0][1],
        positions3[0][2]
    )
    ax.plot(
        positions4[0][0],
        positions4[0][1],
        positions4[0][2]
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Trajectory of Single Particle (Overshoot)")
    plt.show()

    """
if __name__ == "__main__":
    main()




            
            