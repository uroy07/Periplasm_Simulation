import numpy as np
import matplotlib.pyplot as plt

def sphere_absorb(nSteps, D, dt, R, numMolec):
    #variable that is 0 if the particle is inside the sphere and 1 if the particle has left the sphere
    noMolec = 0
    times =[0]
    
    #to track number of molecules
    molTrack = [numMolec] * (nSteps + 1)
    
    sqAvg = [0] * (nSteps + 1)
    xNew, yNew, zNew = 0, 0 ,0
    
    #tracking number of molecules in the sphere and the total square displacement
    for mol in range(numMolec):
        for num in range(nSteps):
            if(noMolec == 0):
                xNew += np.sqrt(2 * D * dt) * np.random.randn()
                yNew += np.sqrt(2 * D * dt) * np.random.randn()
                zNew += np.sqrt(2 * D * dt) * np.random.randn()

            if(np.sqrt(xNew ** 2 + yNew ** 2 + zNew ** 2) > R):
                molTrack[num + 1] -= 1
                noMolec = 1
            else:
                sqAvg[num + 1] = xNew ** 2 + yNew ** 2 + zNew ** 2
            
        noMolec = 0
        xNew, yNew, zNew = 0, 0 ,0
    #finding MSD
    for num in range(nSteps + 1):
        if(num > 0): 
            times.append(times[num-1] + dt)
            sqAvg[num] = np.sqrt(sqAvg[num]/numMolec)

    return [sqAvg, times, molTrack]
            
sphere = sphere_absorb(300, 1, 0.0001, 0.1, 500)

#plotting RMSD vs. time
plt.plot(sphere[1], sphere[0])
plt.xlabel("Time")
plt.ylabel("RMSD")
plt.show()

#plotting probability vs. time
for i in range(len(sphere[2])):
    sphere[2][i] /= 500

plt.plot(sphere[1], sphere[2])
plt.xlabel("Time")
plt.ylabel("P(Particle in Sphere)")
plt.show()
