import numpy as np
import matplotlib.pyplot as plt
from diffusion_cylinder_pcb import cylinder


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

        magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)

        #continuing to reflect until within bounds using incident vector
        while(magnitudeNew > R  or zNew < 0 or zNew > L):
            if(magnitudeNew > R):
                m = (yNew - yi) / (xNew - xi)
                b = -m * xi + yi

                x1 = (- 2 * m * b + np.sqrt(4 * m ** 2 * b **2 - 4 * (1 + m ** 2) * (b ** 2 - R ** 2))) / (2 * (1 + m**2))
                x2 = (- 2 * m * b - np.sqrt(4 * m ** 2 * b **2 - 4 * (1 + m ** 2) * (b ** 2 - R ** 2))) / (2 * (1 + m**2))
                y1 = m * x1 + b
                y2 = m * x2 + b

                d1 = np.sqrt((xNew - x1) ** 2 + (yNew - y1) ** 2)
                d2 = np.sqrt((xNew - x2) ** 2 + (yNew - y2) ** 2)

                point = [0, 0]
                
                if(d1 <= d2):
                    point = [x1, y1]
                else:
                    point = [x2, y2]

                vectorN = [1, point[1]/point[0]]
                vectorN_mag = np.sqrt(vectorN[0] ** 2 + vectorN[1] ** 2)
                vector = [point[0] - xi, point[1]- yi]

                projN = ((vector[0] * vectorN[0] + vector[1] * vectorN[1]) / (vectorN_mag ** 2)) * np.array(vectorN)
            
                vectorNew = vector - 2 * projN

                pointFinal = [vectorNew[0] + point[0], vectorNew[1] + point[1]]

                xi, yi = point
                xNew, yNew = pointFinal[0], pointFinal[1]

            if(zNew <0 or zNew>L):
                zNew = zNew % L

            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)

        #tracking positions
        positions[0].append(xNew)
        positions[1].append(yNew)
        positions[2].append(zNew)

    return positions

def main():
    #simulating particles using both incident and overshoot boundary conditions
    steps = 1000
    N = 1000
    sqMean = [0] * (steps + 1)
    sqMean1 = [0] * (steps + 1)

    for i in range(N):
        positions = cylinder_incident(0, 0, 1, steps, 2, 0.001, 0.8, 2)
        positions1 = cylinder(0, 0, 1, steps, 2, 0.001, 0.8, 2)
        for j in range(steps + 1):
            sqMean[j] += (positions[0][j] - positions[0][0]) ** 2 + (positions[1][j] - positions[1][0]) ** 2 + (positions[2][j] - positions[2][0]) ** 2
            sqMean1[j] += (positions1[0][j] - positions1[0][0]) ** 2 + (positions1[1][j] - positions1[1][0]) ** 2 + (positions1[2][j] - positions1[2][0]) ** 2

    for i in range(steps + 1):
        sqMean[i] = sqMean[i]/N
        sqMean1[i] = sqMean1[i]/N

    timepoints = getTimes(steps, 0.001)

    #graphing MSD vs time
    plt.plot(timepoints, sqMean, label="Incident")
    plt.plot(timepoints, sqMean1, label="Overshoot")
    plt.xlabel("Time")
    plt.ylabel("MSD")
    plt.legend()
    plt.show()

    #graphing trajectories of four particles
    positions2 = cylinder_incident(0, 0, 0.25, steps, 2, 0.001, 0.8, 2)
    positions3 = cylinder_incident(0.2, 0.2, 1.25, steps, 2, 0.001, 0.8, 2)
    positions4 = cylinder_incident(-0.2, -0.2, 1.75, steps, 2, 0.001, 0.8, 2)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(
        positions1[0],
        positions1[1],
        positions1[2]
    )
    ax.plot(
        positions2[0],
        positions2[1],
        positions2[2]
    )
    ax.plot(
        positions3[0],
        positions3[1],
        positions3[2]
    )
    ax.plot(
        positions4[0],
        positions4[1],
        positions4[2]
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Trajectories of Four Particles Staring at Different Points")
    plt.show()

if __name__ == "__main__":
    main()