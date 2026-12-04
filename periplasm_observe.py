import numpy as np
import matplotlib.pyplot as plt
from diffusion_periplasm import getTimes, periplasm

def periplasm_observe(positions, times, dt, nSteps, t_obs):
    number_observations = round(dt * nSteps / t_obs)
    positions_obs = [[0] * number_observations for i in range(3)]
    times_obs = [0] * number_observations

    i_obs = 0
    i = 0

    #adds positions at the specified times into an array with positions
    for num in times:
        if round(num % t_obs) == 0:
            positions_obs[0][i_obs] = positions[0][i]
            positions_obs[1][i_obs] = positions[1][i]
            positions_obs[2][i_obs] = positions[2][i]

            times_obs[i_obs] = times[i]
            i_obs += 1

        i += 1

def main():
    

        

