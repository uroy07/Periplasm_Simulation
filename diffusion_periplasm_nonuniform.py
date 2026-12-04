import numpy as np
import matplotlib.pyplot as plt

#generates timepoints
def getTimes(nSteps, dt):
    times =[0]

    for num in range(nSteps):
        times.append(times[num] + dt)

    return times

def nonuniform_periplasm(x, y, z, nSteps, D, dt, R1, R2, L1, L2):
    #initializing position
    positions = [[x], [y], [z]]
    xNew, yNew, zNew = x, y, z

    for num in range(nSteps):

        #finding next position
        xNew += np.sqrt(2 * D * dt) * np.random.randn()
        yNew += np.sqrt(2 * D * dt) * np.random.randn()
        zNew += np.sqrt(2 * D * dt) * np.random.randn()

        #finding correct magnitude and whether reflection is necessary
        magnitudeNew = 0
        cont = True

        if(zNew > L1/2 and np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L1/2) ** 2) < R1):
            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L1/2) ** 2)
        elif(zNew > L2/2 and np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L2/2) ** 2) > R2):
            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L2/2) ** 2) 
        elif(zNew < -L1/2 and np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - (-L1/2)) ** 2) < R1):
            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - (-L1/2)) ** 2)
        elif(zNew < -L2/2 and np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - (-L2/2)) ** 2) > R2):
            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - (-L2/2)) ** 2)
        elif ((zNew <= -L1 / 2 and zNew >= -L2 / 2) or (zNew >= L1 / 2 and zNew <= L2 / 2)) and np.sqrt(xNew ** 2 + yNew ** 2) < R1:
            cont = False 
        elif(zNew <= L2/2 and zNew >= -L2/2 and (np.sqrt(xNew ** 2 + yNew ** 2) > R2 or np.sqrt(xNew ** 2 + yNew ** 2) < R1)):
            magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)  
        else:
            cont = False  

        #continuing to reflect until within bounds
        while(cont):  
            unitNewX, unitNewY = xNew / magnitudeNew, yNew / magnitudeNew

            if(zNew > L1/2 and magnitudeNew < R1):
                unitNewZ = (zNew - L1/2) / magnitudeNew
                d = R1 - magnitudeNew
                xNew, yNew, zNew = xNew + 2 * d * unitNewX, yNew + 2 * d * unitNewY, zNew + 2 * d * unitNewZ          
            elif(zNew > L2/2 and magnitudeNew > R2):
                unitNewZ = (zNew - L2/2) / magnitudeNew
                d = magnitudeNew - R2
                xNew, yNew, zNew = xNew - 2 * d * unitNewX, yNew - 2 * d * unitNewY, zNew - 2 * d * unitNewZ
            elif(zNew < -L1/2 and magnitudeNew < R1):
                unitNewZ = (zNew - (-L1/2))/ magnitudeNew
                d = R1 - magnitudeNew
                xNew, yNew, zNew = xNew + 2 * d * unitNewX, yNew + 2 * d * unitNewY, zNew + 2 * d * unitNewZ
            elif(zNew < -L2/2 and magnitudeNew > R2):
                unitNewZ = (zNew - (-L2/2)) / magnitudeNew
                d = magnitudeNew - R2
                xNew, yNew, zNew = xNew - 2 * d * unitNewX, yNew - 2 * d * unitNewY, zNew - 2 * d * unitNewZ
            elif ((zNew <= -L1 / 2 and zNew >= -L2 / 2) or (zNew >= L1 / 2 and zNew <= L2 / 2)) and np.sqrt(xNew ** 2 + yNew ** 2) < R1:
                pass
            elif(magnitudeNew < R1):
                d = R1 - magnitudeNew
                xNew, yNew = xNew + 2 * d * unitNewX, yNew + 2 * d * unitNewY
            else:
                d = magnitudeNew - R2
                xNew, yNew = xNew - 2 * d * unitNewX, yNew - 2 * d * unitNewY

            if(zNew > L1/2 and np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L1/2) ** 2) < R1):
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L1/2) ** 2)
            elif(zNew > L2/2 and np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L2/2) ** 2) > R2):
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - L2/2) ** 2)
            elif(zNew < -L1/2 and np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - (-L1/2)) ** 2) < R1):
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - (-L1/2)) ** 2)
            elif(zNew < -L2/2 and np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - (-L2/2)) ** 2) > R2):
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2 + (zNew - (-L2/2)) ** 2)
            elif ((zNew <= -L1 / 2 and zNew >= -L2 / 2) or (zNew >= L1 / 2 and zNew <= L2 / 2)) and np.sqrt(xNew ** 2 + yNew ** 2) < R1:
                cont = False            
            elif(zNew <= L2/2 and zNew >= -L2/2  and (np.sqrt(xNew ** 2 + yNew ** 2) > R2 or np.sqrt(xNew ** 2 + yNew ** 2) < R1)):
                magnitudeNew = np.sqrt(xNew ** 2 + yNew ** 2)
            else:
                cont = False  

        #tracking positions
        positions[0].append(xNew)
        positions[1].append(yNew)
        positions[2].append(zNew)

    return positions

#simulating particles
D = 0.7
dt = 0.000001
R1 = 0.48
R2 = 0.5
L1 = 2.94
L2 = 3
steps = 100000
N = 1000
timepoints = getTimes(steps, dt)

#finding MSD
rmsd = [0] * (steps + 1)

for i in range(N):

    positions1 = nonuniform_periplasm(0.48, 0, -1.475, steps, D, dt, R1, R2, L1, L2)
    #if(i+1) % 10 == 0:
    print("Particle number " + str(i + 1) + " of " + str(N) + " has been simulated.")
    for j in range(steps + 1):
        rmsd[j] += (positions1[0][j] - positions1[0][0]) ** 2 + (positions1[1][j] - positions1[1][0]) ** 2 + (positions1[2][j] - positions1[2][0]) ** 2

for i in range(steps + 1):
    rmsd[i] = np.sqrt(rmsd[i]/N)

#graphing MSD vs time
plt.plot(timepoints, rmsd)
plt.xlabel("Time (s)")
plt.ylabel("RMSD (um)")
plt.title("Nonuniform Periplasm, Timestep: " + str(dt) + ", D: " + str(D) + ", R1: " + str(R1) + ", R2: " + str(R2) + ", L1: " + str(L1) + ", L2: " + str(L2) + ", Steps: " + str(steps) + ", N: " + str(N))
plt.show()

#graphing trajectories of four particles
positions2 = nonuniform_periplasm(0, 0.48, 1, steps, D, dt, R1, R2, L1, L2)
positions3 = nonuniform_periplasm(0, -0.5, -1, steps, D, dt, R1, R2, L1, L2)
positions4 = nonuniform_periplasm(0, 0, 1.96, steps, D, dt, R1, R2, L1, L2)

#plotting the mesh for the boundaries
fig = plt.figure(figsize=(6,6))
ax = fig.add_subplot(111, projection="3d")

theta = np.linspace(0, 2 * np.pi, 100)      
phi = np.linspace(0, np.pi/2, 50)

phi, theta = np.meshgrid(phi, theta)
x = R1 * np.cos(theta) * np.sin(phi)
y = R1 * np.sin(theta) * np.sin(phi)
z = R1 * np.cos(phi) + L1/2

x2 = R2 * np.cos(theta) * np.sin(phi)
y2 = R2 * np.sin(theta) * np.sin(phi)
z2 = R2 * np.cos(phi) + L2/2

ax.plot_wireframe(x, y, z, color='gray', linewidth=0.05)
ax.plot_wireframe(x2, y2, z2, color='gray', linewidth=0.05)

phi = np.linspace(np.pi/2, np.pi, 50)
phi, theta = np.meshgrid(phi, theta)

xd1 = R1 * np.cos(theta) * np.sin(phi)
yd1 = R1 * np.sin(theta) * np.sin(phi)
zd1 = R1 * np.cos(phi) - L1/2

xd2 = R2 * np.cos(theta) * np.sin(phi)
yd2 = R2 * np.sin(theta) * np.sin(phi)
zd2 = R2 * np.cos(phi) - L2/2

ax.plot_wireframe(xd1, yd1, zd1, color='gray', linewidth=0.05)
ax.plot_wireframe(xd2, yd2, zd2, color='gray', linewidth=0.05)

zc1 = np.linspace(-L1/2, L1/2, 50)
theta1, zc1 = np.meshgrid(theta, zc1)
xc1 = R1 * np.cos(theta1)
yc1 = R1 * np.sin(theta1)

zc2 = np.linspace(-L2/2 , L2/2, 50)
theta2, zc2 = np.meshgrid(theta, zc2)
xc2 = R2 * np.cos(theta2)
yc2 = R2 * np.sin(theta2)

ax.plot_wireframe(xc1, yc1, zc1, color='gray', linewidth=0.1)
ax.plot_wireframe(xc2, yc2, zc2, color='gray', linewidth=0.1)

ax.set_box_aspect([1,1,1])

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
#ax.set_title("Trajectories of Four Particles Staring at Different Points")
plt.show()