import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#generates timepoints
def getTimes(steps, dt):
    times = np.arange(0, (steps + 1) * dt, dt)

    return times

#generates uniform starting positions within the periplasm
def rand_pos(N, R1, R2, L, rng = None):
    rng = np.random.default_rng(rng)
    V_cyl = np.pi * (R2 ** 2 - R1 ** 2) * L
    V_caps = 4/3 * np.pi * (R2 ** 3 - R1 ** 3)
    in_cyl = rng.random(N) < V_cyl / (V_cyl + V_caps)

    pts = np.empty((N,3))

    n = in_cyl.sum()
    r   = np.sqrt(rng.uniform(R1**2, R2**2, n))
    phi = rng.uniform(0, 2*np.pi, n)
    z   = rng.uniform(0, L, n)
    pts[in_cyl] = np.column_stack([r*np.cos(phi), r*np.sin(phi), z])

    m = N - n
    r = np.cbrt(rng.uniform(R1**3, R2**3, m))
    u = rng.normal(size=(m, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    p = r[:, None] * u
    p[:, 2] += (u[:, 2] > 0) * L
    pts[~in_cyl] = p

    return pts

#simulates nSteps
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

#runs simulation with given parameters and saves the traj
def all_pos_sim(N, steps, D, dt, R1, R2, L):
    name = "simulations_uniform/11172026/traj_" + str(N) + "_" + str(steps) + "_" + str(D) + "_" + str(dt)
    pts0 = rand_pos(N, R1, R2, L)
    all_traj = np.empty((N, 3, steps + 1))
    for i in range(N):
        positions = periplasm(pts0[i][0], pts0[i][1], pts0[i][2], steps, D, dt, R1, R2, L)
        print("particle number", i, "has been simulated")
        all_traj[i, 0] = positions[0]
        all_traj[i, 1] = positions[1]
        all_traj[i, 2] = positions[2]

    np.save(name, all_traj)

#returns x and z positions for given dt_obs (simulation)
def obs_positions(N, steps, dt, dt_obs, times, path):
    traj = np.load(path, mmap_mode='r')
    times_obs = np.arange(0, (steps + 1) * dt, dt_obs)
    x_obs = np.zeros(len(times_obs))
    z_obs = np.zeros(len(times_obs))
    all_traj = np.empty((N, 2, len(times_obs)))

    for i in range(N):
        for j in range(len(times_obs)):
            idx = round(times_obs[j] / dt)
            x_obs[j] = traj[i, 0][idx]
            z_obs[j] = traj[i, 2][idx]


        all_traj[i, 0] = x_obs
        all_traj[i, 1] = z_obs

    return all_traj

#finds MSD for simulation data
def MSD(N, steps, dt, dt_obs, times):
    #initializing arrays for observed times, counter, and observed positions
    times_obs = np.arange(0, (steps + 1) * dt, dt_obs)
    n_obs = len(times_obs)
    counter = np.zeros(n_obs, dtype=int)
    obs_pos = obs_positions(N, steps, dt, dt_obs, times, "simulations_uniform/11192026/traj_50_5000000_0.7_1e-06.npy")

    #initializing sq_disp and disp
    sq_disp = [np.empty(N * (n_obs - L)) for L in range(n_obs)]
    disp_x = [np.empty(N * (n_obs - L)) for L in range(n_obs)]
    disp_z = [np.empty(N * (n_obs - L)) for L in range(n_obs)]

    for i in range(N):
        x=obs_pos[i, 0]
        z=obs_pos[i, 1] 
        print("particle", i, "MSD has been calculated")

        for j in range(len(times_obs)):
            for k in range(j, len(times_obs)):
                delta_t = times_obs[k] - times_obs[j]
                lag = round(delta_t/dt_obs)
                sq_disp[lag][counter[lag]] = (x[k] - x[j]) ** 2 + (z[k] - z[j]) ** 2
                disp_x[lag][counter[lag]] = x[k] - x[j]
                disp_z[lag][counter[lag]] = z[k] - z[j]
                counter[lag] += 1
    

    valid = counter > 1
    counter = counter[valid]
    times_obs = times_obs[valid]

    disp_x = [s for s, k in zip(disp_x, valid) if k]
    disp_z = [s for s, k in zip(disp_z, valid) if k]
    sq_disp = [s for s, k in zip(sq_disp, valid) if k]

    mean_disp_x = np.array([s.mean() for s in disp_x])
    mean_disp_z = np.array([s.mean() for s in disp_z])
    MSD_temp = np.array([s.mean() for s in sq_disp])
    SEM_temp = np.array([s.std() / np.sqrt(len(s)) for s in sq_disp])
    SEM_x = np.array([s.std() / np.sqrt(len(s)) for s in disp_x])
    SEM_z = np.array([s.std() / np.sqrt(len(s)) for s in disp_z])

    return times_obs, MSD_temp, SEM_temp, counter, sq_disp, mean_disp_x, mean_disp_z, SEM_x, SEM_z

#organizes experimental trajectories
def pos_exp(times, x_pos, y_pos):
    i = 0
    all_particles = []
    while i < len(times):
        particle_x=[]
        particle_y=[]
        times_p = []
        while True:
            particle_x.append(x_pos[i])
            particle_y.append(y_pos[i])
            times_p.append(times[i])
            i += 1
            if i == len(times) or times[i] == 0:
                break
        all_particles.append([times_p, particle_x, particle_y])

    return all_particles

#finds MSD for experimental data
def MSD_exp(times_all, dt_obs, all_p):
    maximum = 0
    for i in range(len(times_all)):
        if times_all[i] > maximum:
            maximum = times_all[i]

    n_max = round(maximum/dt_obs)
    counter = np.zeros(n_max + 1, dtype=int)
    times = np.arange(n_max + 1) * dt_obs

    n_points = sum(len(p[0]) for p in all_p)

    sq_disp = np.empty((n_max + 1, n_points))
    disp_x = np.empty((n_max + 1, n_points))
    disp_y = np.empty((n_max + 1, n_points))
                       
    for i in range(len(all_p)):
        x=all_p[i][1]
        y=all_p[i][2]
        t=all_p[i][0]
        for j in range(len(all_p[i][0])):
            for k in range(j, len(all_p[i][0])):
                delta_t = t[k] - t[j]
                lag = round(delta_t/dt_obs)
                sq_disp[lag][counter[lag]] = (x[k] - x[j]) ** 2 + (y[k] - y[j]) ** 2
                disp_x[lag][counter[lag]] = x[k] - x[j]
                disp_y[lag][counter[lag]] = y[k] - y[j]
                counter[lag] += 1

    valid = counter > 1
    times = times[valid]
    sq_disp = [sq_disp[L, :counter[L]] for L in np.where(valid)[0]] 
    disp_x = [disp_x[L, :counter[L]] for L in np.where(valid)[0]]
    disp_y = [disp_y[L, :counter[L]] for L in np.where(valid)[0]]  

    MSD_exp = np.array([s.mean() for s in sq_disp])
    SEM_exp = np.array([s.std() / np.sqrt(len(s)) for s in sq_disp])
    mean_disp_x = np.array([s.mean() for s in disp_x])
    mean_disp_y = np.array([s.mean() for s in disp_y])
    SEM_x = np.array([s.std() / np.sqrt(len(s)) for s in disp_x])
    SEM_y = np.array([s.std() / np.sqrt(len(s)) for s in disp_y])


    return times, MSD_exp, SEM_exp, mean_disp_x, mean_disp_y, SEM_x, SEM_y

#finds mean displacement for simulation data without using pairwise differences
def MD_chronological(N, steps, dt, dt_obs, times):
    times_obs = np.arange(0, (steps + 1) * dt, dt_obs)
    n_obs = len(times_obs)
    obs_pos = obs_positions(N, steps, dt, dt_obs, times, "simulations_uniform/11192026/traj_50_5000000_0.7_1e-06.npy")

    MD_x = np.zeros(n_obs)
    MD_z = np.zeros(n_obs)

    for i in range(N):
        x=obs_pos[i, 0]
        z=obs_pos[i, 1]
        
        for j in range(n_obs):
            MD_x[j] += x[j] - x[0]
            MD_z[j] += z[j] - z[0]
    
    return times_obs, MD_x/N, MD_z/N        

def main():
    #simulating particles
    #parameters
    D = 0.7
    dt = 0.000001
    R1 = 0.48
    R2 = 0.50
    L = 3
    steps = 5000000
    N = 50


    #Mean displacement for simulation data with 0.01s exposure time
    timepoints = getTimes(steps, dt)
    MSD_10_sim = MD_chronological(N, steps, dt, 0.01, timepoints)

    plt.plot(MSD_10_sim[0], MSD_10_sim[1], label = "x")
    plt.plot(MSD_10_sim[0], MSD_10_sim[2], label = "z")

    plt.xlabel("Time (s)")
    plt.ylabel("Mean displacement (um)")
    plt.title("Mean displacement for simulation with 0.01s exposure time")
    np.savez("simulations_uniform/12032026/displacement_sim_not_lag.npz", 
             times=MSD_10_sim[0], md_x=MSD_10_sim[1], md_y=MSD_10_sim[2])
    plt.legend()
    plt.show()

    
    #analyzing Halo alone
    file_halo = "Halo-Alone_10ms_All_Replicates_Simplified_Trajectory_Data.xlsx"
    table = pd.read_excel(file_halo, sheet_name="Trajectory_Localizations")
    
    time_s = table["time_s"].to_numpy()
    x_um = table["x_um"].to_numpy()
    y_um = table["y_um"].to_numpy()
    
    all_pos = pos_exp(time_s, x_um, y_um)
    MSD_e = MSD_exp(time_s, 0.01, all_pos)

    np.savez("simulations_uniform/11192026/halo.npz",
         times=MSD_e[0], msd=MSD_e[1], sem=MSD_e[2],
         disp_x=MSD_e[3], disp_y=MSD_e[4], sem_x=MSD_e[5], sem_y=MSD_e[6])

    #analyzing Halo-SurA
    file_halo_surA = "Halo-SurA_10ms_All_Replicates_Simplified_Trajectory_Data.xlsx"
    sheets = ["R1_Localizations", "R2_Localizations", "R3_Localizations", "R4_Localizations"]
    table_sura = pd.concat([pd.read_excel(file_halo_surA, sheet_name=s) for s in sheets],
                       ignore_index=True)
    
    time_sura = table_sura["time_s"].to_numpy()
    x_sura = table_sura["x_um"].to_numpy()
    y_sura = table_sura["y_um"].to_numpy()

    all_pos_sura = pos_exp(time_sura, x_sura, y_sura)
    MSD_sura = MSD_exp(time_sura, 0.01, all_pos_sura)

    np.savez("simulations_uniform/11192026/sura.npz",
         times=MSD_sura[0], msd=MSD_sura[1], sem=MSD_sura[2],
         disp_x=MSD_sura[3], disp_y=MSD_sura[4], sem_x=MSD_sura[5], sem_y=MSD_sura[6])


    #analyzing simulation data

    #The line below runs the simulation for N particles and is commented out.
    #all_pos_sim(N, steps, D, dt, R1, R2, L)

    MSD_obs_10 = MSD(N, steps, dt, 0.01, timepoints)
    np.savez("simulations_uniform/11192026/sim_10ms.npz",
         times=MSD_obs_10[0], msd=MSD_obs_10[1], sem=MSD_obs_10[2],
         counter=MSD_obs_10[3], disp_x=MSD_obs_10[5], disp_z=MSD_obs_10[6])
    MSD_obs_200 = MSD(N, steps, dt, 0.2, timepoints)
    np.savez("simulations_uniform/11192026/sim_200ms.npz",
         times=MSD_obs_200[0], msd=MSD_obs_200[1], sem=MSD_obs_200[2],
         counter=MSD_obs_200[3], disp_x=MSD_obs_200[5], disp_z=MSD_obs_200[6])
    MSD_obs_500 = MSD(N, steps, dt, 0.5, timepoints)
    np.savez("simulations_uniform/11192026/sim_500ms.npz",
         times=MSD_obs_500[0], msd=MSD_obs_500[1], sem=MSD_obs_500[2],
         counter=MSD_obs_500[3], disp_x=MSD_obs_500[5], disp_z=MSD_obs_500[6])


    #experimental MSD vs time, complete
    plt.errorbar(MSD_e[0], MSD_e[1], yerr=MSD_e[2], fmt='ro-', capsize=3, label = "10 ms, Halo")
    plt.errorbar(MSD_sura[0], MSD_sura[1], yerr=MSD_sura[2], fmt='bo-', capsize=3, label = "10 ms, Halo-SurA")
    plt.xlabel("Time (s)")
    plt.ylabel("MSD (um ^ 2)")
    plt.legend()
    plt.title("Halo vs. Halo-SurA at 10ms exposure time")
    plt.savefig("simulations_uniform/11192026/Halo_Halo_SurA_10ms")
    plt.show()

    #experimental MSD vs time, cut off
    plt.errorbar(MSD_e[0], MSD_e[1], yerr=MSD_e[2], fmt='ro-', capsize=3, label = "10 ms, Halo")
    plt.errorbar(MSD_sura[0], MSD_sura[1], yerr=MSD_sura[2], fmt='bo-', capsize=3, label = "10 ms, Halo-SurA")
    plt.xlim(0, 1)
    plt.xlabel("Time (s)")
    plt.ylabel("MSD (um ^ 2)")
    plt.legend()
    plt.title("Halo vs. Halo-SurA at 10ms exposure time")
    plt.savefig("simulations_uniform/11192026/Halo_Halo_SurA_10ms_shortened")
    plt.show()

    #experimental displacement vs. time for Halo
    plt.errorbar(MSD_e[0], MSD_e[3], yerr=MSD_e[5], fmt='ro-', capsize=3, label = "x")
    plt.errorbar(MSD_e[0], MSD_e[4], yerr=MSD_e[6], fmt='bo-', capsize=3, label = "y")
    #plt.xlim(0, 1)
    plt.xlabel("Time (s)")
    plt.ylabel("Mean displacement (um)")
    plt.legend()
    plt.title("Mean displacement graphs for Halo Alone")
    plt.savefig("simulations_uniform/11192026/Halo_disp_10ms")
    plt.show()

    #experimental displacement vs. time for Halo-SurA
    plt.errorbar(MSD_sura[0], MSD_sura[3], yerr=MSD_sura[5], fmt='ro-', capsize=3, label = "x")
    plt.errorbar(MSD_sura[0], MSD_sura[4], yerr=MSD_sura[6], fmt='bo-', capsize=3, label = "y")
    #plt.xlim(0, 1)
    plt.xlabel("Time (s)")
    plt.ylabel("Mean displacement (um)")
    plt.legend()
    plt.title("Mean displacement graphs for Halo-SurA")
    plt.savefig("simulations_uniform/11192026/Halo_SurA_disp_10ms")
    plt.show()   

    #experimental displacement vs. time for Halo-SurA
    plt.errorbar(MSD_obs_10[0], MSD_obs_10[5], yerr=MSD_obs_10[7], fmt='ro-', capsize=3, label = "x")
    plt.errorbar(MSD_obs_10[0], MSD_obs_10[6], yerr=MSD_obs_10[8], fmt='bo-', capsize=3, label = "z")
    #plt.xlim(0, 1)
    plt.xlabel("Time (s)")
    plt.ylabel("Mean displacement (um)")
    plt.legend()
    plt.title("Mean displacement graphs for 10ms simulation")
    plt.savefig("simulations_uniform/11192026/sim_disp_10ms")
    plt.show() 
    
    #graphing MSD vs time for simulation
    plt.errorbar(MSD_obs_10[0], MSD_obs_10[1], yerr= MSD_obs_10[2], fmt='ro-', capsize=3,label = "10ms, sim")
    plt.errorbar(MSD_obs_200[0], MSD_obs_200[1], yerr= MSD_obs_200[2], fmt='bo-', capsize=3,label = "200ms, sim")
    plt.errorbar(MSD_obs_500[0], MSD_obs_500[1], yerr= MSD_obs_500[2], fmt='go-', capsize=3,label = "500ms, sim")
    plt.xlabel("Time (s)")
    plt.ylabel("MSD (um^2)")
    #plt.xlim(0, 0.5)
    plt.legend()
    plt.title("Diffusion in the Periplasm at various exposure times (simulation)")
    plt.savefig("simulations_uniform/11192026/sim_10_200_500ms")
    plt.show()

    #graphing trajectories of four particles (commented out because takes time and not necessary right now)
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    positions1 = periplasm(-0.48, 0, 0, steps, D, dt, R1, R2, L)
    positions2 = periplasm(-0.49, 0, 1, steps, D, dt, R1, R2, L)
    positions3 = periplasm(0.49, 0, 1, steps, D, dt, R1, R2, L)
    positions4 = periplasm(0, 0, 3.48, steps, D, dt, R1, R2, L)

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
    """

if __name__ == "__main__":
    main()
