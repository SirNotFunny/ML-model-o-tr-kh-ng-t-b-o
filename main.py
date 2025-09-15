import random
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import csv

save_path = r"D:\UNI SOURCES\AI for cell impedance\result weight and bias"

os.makedirs(os.path.dirname(save_path), exist_ok=True)

COLS = [
    "euclid_distance",
    "vertical_margin_diff",
    "peakdiffProp",
    "left_slope",
    "mid_slope",
    "right_slope",
    "left_ellipse_prop",
    "right_ellipse_prop",
    "standard_deviation",
]

LABELS = [
    "label"
]

def x_data(csv_path=r"D:\UNI SOURCES\AI for cell impedance\featuresBasedForCountCellSig-jasmine\data\true_instance_featureExtraction.csv"):
    df = pd.read_csv(csv_path, usecols=COLS + LABELS)
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    x_data = df[COLS].values.astype(np.float32)
    return x_data

def y_data(csv_path=r"D:\UNI SOURCES\AI for cell impedance\featuresBasedForCountCellSig-jasmine\data\true_instance_featureExtraction.csv"):
    df = pd.read_csv(csv_path, usecols=COLS + LABELS)
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    y_data = df[LABELS].values.astype(np.float32)
    return y_data

def weight():
    return (np.random.randn(9, 1).astype(np.float32))

def bias():
    return np.float32(0.0)

def Linear(x_data, weight, bias):
    return np.dot(x_data, weight) + bias

def MSE(result, y_data):
    return np.mean((y_data - result) ** 2)

def reLu(z):
    return np.maximum(z, 0)

def SGD(x_data, y_data, weight, bias, epochs, eta=1e-3, batch_size=1, max_samples=None):
    m = len(x_data)
    mse_list = []
    for epoch in range(epochs):
        indices = np.random.permutation(m)
        if max_samples is not None and max_samples < m:
            indices = indices[:max_samples]
        x_epoch, y_epoch = x_data[indices], y_data[indices]
        n = len(x_epoch)
        for i in range(0, n, batch_size):
            x_batch = x_epoch[i:i+batch_size]
            y_batch = y_epoch[i:i+batch_size]
            temp = np.dot(x_batch, weight) + bias                 #size = (B,1)
            p = reLu(temp)                                  #size = (B,1)
            err = (p - y_batch)                           # d/dp (derivative) of MSE: 2*(p - y) / 2 -> (p - y)
            mask = (temp > 0).astype(x_batch.dtype)          # derivative of relu(z)
            dL_dz = err * mask                         # derivative * derivative = derivative
            B = len(x_batch)
            grad_w = np.dot(x_batch.T, dL_dz) / B   #.T means transpose
            grad_b = np.mean(dL_dz)
            weight -= eta * grad_w
            bias   -= eta * grad_b
        z_epoch = np.dot(x_epoch, weight) + bias 
        y_pred = reLu(z_epoch)
        mse = np.mean((y_epoch - y_pred) ** 2)
        mse_list.append(mse)
        print(f"Epoch {epoch+1}/{epochs} - MSE: {mse:.6f}")
    return weight, bias, mse, mse_list

x = x_data()
y = y_data()
w = weight()
b = bias()
mse_list = []
epochs = 100 #run 100 times
forward = Linear(x, w, b)
w, b, final_mse, mse_list = SGD(x, y, w, b, epochs, eta=1e-3, batch_size=1, max_samples=5000)
print("Final MSE:", float(final_mse))
print("Weight:", w)
print("Bias:", b)

# plot
plt.figure(figsize=(8,5))
plt.plot(range(1, len(mse_list)+1), mse_list, marker='o')
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("MSE Progression ")
plt.grid(True)
plt.show()
