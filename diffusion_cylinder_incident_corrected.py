import numpy as np
from scipy.special import j0, j1, jn_zeros
import matplotlib.pyplot as plt
from diffusion_cylinder_pcb import cylinder
import numpy as np
from scipy.integrate import simpson

#finding timepoints for each step
def getTimes(nSteps, dt):
    times =[0]

    for num in range(nSteps):
        times.append(times[num] + dt)

    return times

def cylinder_incident(x, y, z, nSteps, D, dt, R, L):
    #initializing position
    positions = [[x], [y], [z]]
    xNew, yNew, zNew = x, y, z

    for num in range(nSteps):
        xi = positions[0][num]
        yi = positions[1][num]
        zi = positions[2][num]

        #finding next position
        xNew = xi + np.sqrt(2 * D * dt) * np.random.randn()
        yNew = yi + np.sqrt(2 * D * dt) * np.random.randn()
        zNew = zi + np.sqrt(2 * D * dt) * np.random.randn()

        magnitudeNew = np.sqrt(xNew ** 2 + yNew  ** 2)

        #continuing to reflect until within bounds using incident vector
        while(magnitudeNew > R  or zNew < 0 or zNew > L):
            if(magnitudeNew > R):
                vector = [xNew - xi, yNew - yi, zNew - zi]

                a = vector[0] **2 + vector[1] **2
                b = 2 * (xi * vector[0] + yi * vector[1])
                c = xi ** 2 + yi ** 2 - R ** 2
    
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

                vectorN = [point[0], point[1], 0]
                vectorN_mag = np.sqrt(vectorN[0] ** 2 + vectorN[1] ** 2)

                projN = ((vector[0] * vectorN[0] + vector[1] * vectorN[1] + vector[2] * vectorN[2]) / (vectorN_mag ** 2))* np.array(vectorN)
            
                vectorNew = vector - 2 * projN

                pointFinal = [vectorNew[0] + point[0], vectorNew[1] + point[1], 2 * (point[2] - zi) + zi]

                xi, yi, zi = point
                xNew, yNew, zNew = pointFinal[0], pointFinal[1], pointFinal[2]

            if(zNew < 0 or zNew > L):
                zNew = zNew % L

            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)

        #tracking positions
        positions[0].append(xNew)
        positions[1].append(yNew)
        positions[2].append(zNew)

    return positions

#calculates the concentration at a specific time and position
def cyl_calc_conc(t, N, R, r0, r, D, alphas):
    conc = 0

    for alpha in alphas:
        term = (N / (np.pi * R ** 2)) * (np.exp(-D * (alpha/R) ** 2 * t) * j0(r * alpha / R) * j0(r0 * alpha / R) / (j0(alpha) ** 2 + j1(alpha) ** 2))
        conc += term

    return conc + N / (np.pi * R ** 2)

#calculates rmsd at a specific time
def cyl_rmsd_analytical(t, N, D, R, r0, r_values, alphas):
    v_r_t = np.array([cyl_calc_conc(t, N, R, r0, r, D, alphas) for r in r_values])
    
    r_squared_v = r_values ** 3 * v_r_t
    r_v = r_values * v_r_t

    num = simpson(r_squared_v, r_values)
    den = simpson(r_v, r_values)

    print("Analytical RMSD at Time " + str(t) + " has been calculated.")

    if num/den >= 0:
        return np.sqrt(num/den)
    
    return None

def main():
    #simulating particles using both incident and overshoot boundary conditions
    steps = 1000
    N = 1000
    rmsd = [0] * (steps + 1)
    rmsd1 = [0] * (steps + 1)
    D = 0.7
    timestep = 1
    R = 0.5
    L = 3
    r0 = 0
    timepoints = getTimes(steps, timestep)
    

    for i in range(N):
        positions = cylinder_incident(0, 0, L/2, steps, D, timestep, R, L)
        print("Particle number " + str(i + 1) + " of " + str(N) + " has been simulated using the incident vector.")
        positions1 = cylinder(0, 0, L/2, steps, D, timestep, R, L)
        print("Particle number " + str(i + 1) + " of " + str(N) + " has been simulated using the overshoot.")

        for j in range(steps + 1):
            rmsd[j] += (positions[0][j] - positions[0][0]) ** 2 + (positions[1][j] - positions[1][0]) ** 2 
            rmsd1[j] += (positions1[0][j] - positions1[0][0]) ** 2 + (positions1[1][j] - positions1[1][0]) ** 2 

    for i in range(steps + 1):
        rmsd[i] = np.sqrt(rmsd[i]/N)
        rmsd1[i] = np.sqrt(rmsd1[i]/N)
    print(len(timepoints))
    #find the anayltical rmsd curve
    alphas = jn_zeros(1, 100)
    r_values = np.linspace(0, R, 1000)
    rmsd_an = [cyl_rmsd_analytical(t, N, D, R, r0, r_values, alphas) for t in timepoints]

    
    #graphing MSD vs time
    plt.plot(timepoints, rmsd, label="Incident")
    plt.plot(timepoints, rmsd1, label="Overshoot")
    plt.plot(timepoints, rmsd_an, label="Theory")
    plt.xlabel("Time (s)")
    plt.ylabel("RMSRD (um)")
    #plt.title("Timestep: " + str(timestep) + ", D: " + str(D) + ", R: " + str(R) + ", Length:" + str(L) + ", Steps: " + str(steps) + ", N: " + str(N))
    plt.legend()
    plt.show()

    #plotting cylindrical mesh
    theta = np.linspace(0, 2 * np.pi, 50)
    z = np.linspace(0, L, 50)

    theta, z = np.meshgrid(theta, z)

    x = R * np.cos(theta)
    y = R * np.sin(theta)   
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_wireframe(x, y, z, color='gray', linewidth=0.5)
    ax.set_box_aspect([1, 1, L])

    ax.plot(
        positions[0],
        positions[1],
        positions[2]
    )
    
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Trajectories of Four Particles Staring at Different Points")
    plt.show()

    #plotting cylindrical mesh
    theta = np.linspace(0, 2*np.pi, 50)
    z = np.linspace(0, L, 50)

    theta, z = np.meshgrid(theta, z)

    x = R * np.cos(theta)
    y = R * np.sin(theta)   
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_wireframe(x, y, z, color='gray', linewidth=0.5)
    ax.set_box_aspect([1, 1, L])

    ax.plot(
        positions1[0],
        positions1[1],
        positions1[2]
    )
    
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Trajectories of Four Particles Staring at Different Points")
    plt.show()

if __name__ == "__main__":
    main()