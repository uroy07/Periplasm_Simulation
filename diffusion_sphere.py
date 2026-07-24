import numpy as np
import matplotlib.pyplot as plt

def sphere(nSteps, D, dt, R):
    #initializing positions and time
    positions = [[0], [0], [0]]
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

def sphere_over(nSteps, D, dt, R):
    #initializing position and time
    positions = [[0], [0], [0]]
    times =[0]
    xNew, yNew, zNew = 0, 0, 0
    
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

def main():
    #finding MSD at each timepoint
    steps = 1000
    N = 1000
    msd = [0] * (steps + 1)
    msd1 = [0] * (steps + 1)

    for i in range(N):
        positions = sphere(steps, 2, 0.001, 0.8) #trajectories when reflection is based on the incident vector
        positions1 = sphere_over(steps, 2, 0.001, 0.8) #trajectories when reflection is based on the overshoot

        for j in range(steps + 1):
            #finding sum of square displacements 
            msd[j] += positions[0][0][j] ** 2 + positions[0][1][j] ** 2 + positions[0][2][j] ** 2
            msd1[j] += positions1[0][0][j] ** 2 + positions1[0][1][j] ** 2 + positions1[0][2][j] ** 2

    #finding MSD by dividing sum of square displacments by N
    for i in range(steps + 1):
        msd[i] = msd[i]/N
        msd1[i] = msd1[i]/N

    #plotting MSD vs. time
    plt.plot(positions[1], msd, label = "Incident")
    plt.plot(positions1[1], msd1, label = "Overshoot")
    plt.xlabel("Time")
    plt.ylabel("MSD")
    plt.legend()
    plt.show()

    #plotting a single particle trajectory for incident condition
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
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

    #plotting a single particle trajectory for overshoot condition
    fig2 = plt.figure()
    ax = fig2.add_subplot(111, projection="3d")
    ax.plot(
        positions1[0][0],
        positions1[0][1],
        positions1[0][2]
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Trajectory of Single Particle (Overshoot)")
    plt.show()

if __name__ == "__main__":
    main()




            
            