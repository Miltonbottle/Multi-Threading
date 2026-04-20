import numpy as np
import time
import multiprocessing
from joblib import Parallel, delayed
import matplotlib.pyplot as plt

# Parameters
N = 500
NUM_MATRICES = 500

# Generate data
constant_matrix = np.random.rand(N, N)
matrices = [np.random.rand(N, N) for _ in range(NUM_MATRICES)]

# Function for multiplication
def multiply(mat):
    return np.dot(mat, constant_matrix)

# Run experiment
def run_experiment(num_threads):
    start = time.time()

    Parallel(n_jobs=num_threads)(
        delayed(multiply)(m) for m in matrices
    )

    end = time.time()
    return end - start

# Main benchmarking
max_threads = 2 * multiprocessing.cpu_count()

results = []

for t in range(1, max_threads + 1):
    print(f"Running with {t} threads...")
    exec_time = run_experiment(t)
    results.append((t, exec_time))

# Extract results
threads = [r[0] for r in results]
times = [r[1] for r in results]

# Speedup calculation
t1 = times[0]
speedup = [t1 / t for t in times]

# Plot Execution Time
plt.figure()
plt.plot(threads, times, marker='o')
plt.xlabel("Threads")
plt.ylabel("Time (seconds)")
plt.title("Execution Time vs Threads")
plt.grid()

# Plot Speedup
plt.figure()
plt.plot(threads, speedup, marker='o')
plt.xlabel("Threads")
plt.ylabel("Speedup")
plt.title("Speedup vs Threads")
plt.grid()

plt.show()