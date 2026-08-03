import numpy as np
import matplotlib.pyplot as plt

#generates timepoints
def getTimes(nSteps, dt):
    times =[0]
    for num in range(nSteps):
        times.append(times[num] + dt)

    return times

def cylinder(x, y, z, nSteps, D, dt, R, L):
    #initializing position
    positions = [[x], [y], [z]]
    xNew, yNew, zNew = x, y, z

    for num in range(nSteps):
        #finding next position
        xNew += np.sqrt(2 * D * dt) * np.random.randn()
        yNew += np.sqrt(2 * D * dt) * np.random.randn()
        zNew += np.sqrt(2 * D * dt) * np.random.randn()

        magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)

        #continuing to reflect until within bounds
        while(magnitudeNew > R  or zNew<0 or zNew>L):
            unitNewX, unitNewY = xNew / magnitudeNew, yNew / magnitudeNew

            if(magnitudeNew > R):
                d = magnitudeNew - R
                xNew, yNew = xNew - 2 * d * unitNewX, yNew - 2 * d * unitNewY

            if(zNew <0 or zNew>L):
                zNew = zNew % L

            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)

        #tracking positions
        positions[0].append(xNew)
        positions[1].append(yNew)
        positions[2].append(zNew)

    return positions

def main():
    #simulating particles
    steps = 100000
    N = 1000
    sqMean = [0] * (steps + 1)

    for i in range(N):
        positions1 = cylinder(0, 0, 1.5, steps, 0.7, 0.000001, 0.5, 3)
        for j in range(steps + 1):
            sqMean[j] += (positions1[0][j] - positions1[0][0]) ** 2 + (positions1[1][j] - positions1[1][0]) ** 2 + (positions1[2][j] - positions1[2][0]) ** 2

    for i in range(steps + 1):
        sqMean[i] = sqMean[i]/N

    timepoints = getTimes(steps, 0.000001)

    #graphing MSD vs time
    plt.plot(timepoints, sqMean)
    plt.xlabel("Time (s)")
    plt.ylabel("MSD (um^2)")
    plt.show()

    #graphing trajectories of four particles
    positions2 = cylinder(0, 0, 0.25, steps, 0.7, 0.000001, 0.5, 3)
    positions3 = cylinder(0.2, 0.2, 1.25, steps, 0.7, 0.000001, 0.5, 3)
    positions4 = cylinder(-0.2, -0.2, 1.75, steps, 0.7, 0.000001, 0.5, 3)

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