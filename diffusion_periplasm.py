import numpy as np
import matplotlib.pyplot as plt

#generates timepoints
def getTimes(nSteps, dt):
    times =[0]

    for num in range(nSteps):
        times.append(times[num] + dt)

    return times

def periplasm(x, y, z, nSteps, D, dt, R1, R2, L):
    #initializing position
    positions = [[x], [y], [z]]
    xNew, yNew, zNew = x, y, z

    for num in range(nSteps):
        #finding next position
        xNew += np.sqrt(2 * D * dt) * np.random.randn()
        yNew += np.sqrt(2 * D * dt) * np.random.randn()
        zNew += np.sqrt(2 * D * dt) * np.random.randn()

        magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)

        if(zNew > L):
            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L) ** 2)
        elif(zNew < 0):
            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + zNew ** 2)

        #continuing to reflect until within bounds
        while(magnitudeNew > R2 or magnitudeNew < R1):  
            unitNewX, unitNewY = xNew / magnitudeNew, yNew / magnitudeNew

            if(zNew > L and magnitudeNew > R2):
                unitNewZ = (zNew - L) / magnitudeNew
                d = magnitudeNew - R2
                xNew, yNew, zNew = xNew - 2 * d * unitNewX, yNew - 2 * d * unitNewY, zNew - 2 * d * unitNewZ
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L) ** 2)
            elif(zNew < 0 and magnitudeNew > R2):
                unitNewZ = zNew / magnitudeNew
                d = magnitudeNew - R2
                xNew, yNew, zNew = xNew - 2 * d * unitNewX, yNew - 2 * d * unitNewY, zNew - 2 * d * unitNewZ
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + zNew ** 2)
            elif(zNew > L and magnitudeNew < R1):
                unitNewZ = (zNew - L) / magnitudeNew
                d = R1 - magnitudeNew
                xNew, yNew, zNew = xNew + 2 * d * unitNewX, yNew + 2 * d * unitNewY, zNew + 2 * d * unitNewZ
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L) ** 2)
            elif(zNew < 0 and magnitudeNew < R1):
                unitNewZ = zNew / magnitudeNew
                d = R1 - magnitudeNew
                xNew, yNew, zNew = xNew + 2 * d * unitNewX, yNew + 2 * d * unitNewY, zNew + 2 * d * unitNewZ
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + zNew ** 2)
            elif(magnitudeNew > R2):
                d = magnitudeNew - R2
                xNew, yNew = xNew - 2 * d * unitNewX, yNew - 2 * d * unitNewY
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)
            else:
                d = R1 - magnitudeNew 
                xNew, yNew = xNew + 2 * d * unitNewX, yNew + 2 * d * unitNewY
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)

        #tracking positions
        positions[0].append(xNew)
        positions[1].append(yNew)
        positions[2].append(zNew)

    return positions

#simulating particles
steps = 1000
N = 1000
sqMean = [0] * (steps + 1)

for i in range(N):
    positions1 = periplasm(0, 0, 1.15, steps, 0.09, 0.001, 0.15, 0.25, 1)
    for j in range(steps + 1):
        sqMean[j] += (positions1[0][j] - positions1[0][0]) ** 2 + (positions1[1][j] - positions1[1][0]) ** 2 + (positions1[2][j] - positions1[2][0]) ** 2

for i in range(steps + 1):
    sqMean[i] = sqMean[i]/N

timepoints = getTimes(steps, 0.001)

#graphing MSD vs time
plt.plot(timepoints, sqMean)
plt.xlabel("Time (us)")
plt.ylabel("MSD")
plt.show()

#graphing trajectories of four particles
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

positions2 = periplasm(-0.15, 0, 0, steps, 0.09, 0.001, 0.15, 0.25, 1)
positions3 = periplasm(0.20, 0, 1, steps, 0.09, 0.001, 0.15, 0.25, 1)
positions4 = periplasm(0, 0, -0.25, steps, 0.09, 0.001, 0.15, 0.25, 1)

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
ax.set_aspect("equal")
ax.set_title("Trajectories of Four Particles Staring at Different Points")
plt.show()
