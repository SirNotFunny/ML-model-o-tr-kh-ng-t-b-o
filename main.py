import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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
    return (np.random.randn(9, 1).astype(np.float32) * 0.01)

def bias():
    return np.float32(0.0)

def Linear(x_data, weight, bias):
    return np.dot(x_data, weight) + bias

def MSE(result, y_data):
    return np.mean((y_data - result) ** 2)

def SGD(x_data, y_data, weight, bias, epochs, eta=1e-3, batch_size=1, max_samples=None):
    m = len(x_data)
    for epoch in range(epochs):
        indices = np.random.permutation(m)
        if max_samples is not None and max_samples < m:
            indices = indices[:max_samples]
        x_epoch, y_epoch = x_data[indices], y_data[indices]
        n = len(x_epoch)

        for i in range(0, n, batch_size):
            x_batch = x_epoch[i:i+batch_size]
            y_batch = y_epoch[i:i+batch_size]
            prediction = np.dot(x_batch, weight) + bias
            loss = y_batch - prediction
            B = len(x_batch)
            grad_w = -(2.0 / B) * np.dot(x_batch.T, loss)
            grad_b = -(2.0 / B) * np.sum(loss)
            weight -= eta * grad_w
            bias   -= eta * grad_b

        y_pred = np.dot(x_epoch, weight) + bias
        mse = np.mean((y_epoch - y_pred) ** 2)
        print(f"Epoch {epoch+1}/{epochs} - MSE: {mse:.6f}")

    return weight, bias

x = x_data()
y = y_data()
x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-8) #standardize
y_mean, y_std = y.mean(), y.std() + 1e-8
y = (y - y_mean) / y_std
w = weight()
b = bias()
epochs = 100
forward = Linear(x, w, b)
mse = MSE(forward, y)
w, b = SGD(x, y, w, b, epochs, eta=1e-4, batch_size=1, max_samples=5000)
print("Final MSE:", float(mse))
