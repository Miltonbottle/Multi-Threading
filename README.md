# 🚀 Multithreading Matrix Multiplication Benchmark

This project benchmarks the performance of parallel matrix multiplication using Python. It evaluates how execution time and speedup scale with the number of threads using **Joblib**.

---

## 📌 Overview

The script performs repeated matrix multiplications and measures:

- ⏱ Execution time vs number of threads  
- ⚡ Speedup vs number of threads  

It helps visualize how parallelism improves (or limits) performance on your CPU.

---

## 🧠 How It Works

- A constant matrix is generated.
- A list of random matrices is created.
- Each matrix is multiplied with the constant matrix.
- Computation is parallelized using `joblib.Parallel`.
- The experiment runs with increasing thread counts.
- Results are plotted using `matplotlib`.

---

## ⚙️ Parameters

| Parameter        | Description                   | Value |
|-----------------|------------------------------|-------|
| `N`             | Matrix size (NxN)            | 500   |
| `NUM_MATRICES`  | Number of matrices           | 500   |
| `max_threads`   | 2 × CPU core count           | Auto  |

---

## 🧪 How to Run

### 1. Install dependencies
```bash
pip install numpy joblib matplotlib
