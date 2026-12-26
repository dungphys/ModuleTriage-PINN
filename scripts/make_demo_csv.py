import csv, random
import numpy as np

D_TRUE =0.1  ## alpha -> to evaluate
random.seed(42)

L = 1 # m
T = 25 # s

sensor_pos = np.arange(0.1, 1.0, 0.2) # relative length, dimensionless

print(sensor_pos)
with open("demo.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["x", "t", "temperature"])
    for x in sensor_pos:
        for t in range(T+1):
            y = np.sin(np.pi * x) *np.exp(-D_TRUE * (np.pi**2) * t / T)
            noise = random.gauss(0, 0.001) # simulate nature of measurement
            writer.writerow([np.round(x,2), t, np.round(y+noise, 6)])

            
        
