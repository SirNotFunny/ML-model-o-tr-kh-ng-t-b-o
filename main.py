import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf 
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
    df = pd.read_csv(csv_path, usecols=COLS)
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    x_data = df.values.astype(np.float32)
    #weight = np.random.rand(9, 1, dtype=float)
    #bias = np.random.rand(5116, 1, dtype=float)
    return x_data

def y_data(csv_path=r"D:\UNI SOURCES\AI for cell impedance\featuresBasedForCountCellSig-jasmine\data\true_instance_featureExtraction.csv"):
    df = pd.read_csv(csv_path, usecols=LABELS)
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    y_data = df.values.astype(np.float32)
    return y_data

def weight():
    weight=np.random.rand(9,1)
    return weight

def bias():
    bias=np.random.rand(5116,1)
    return bias

def Linear(x_data, weight, bias):
    return np.dot(x_data, weight) + bias

def MSE(result, y_data):
    temp = 0
    n = len(y_data)
    for i in range(n):
        temp = temp + (y_data[i] - result[i])**2
    return temp/n

def SGD(x_data, y_data, eta = 0.1, batch_size = 1, weight, epochs=100):
    m = len(x_data)
    for epochs in range(epochs):
        indices = np.random.permutation(m) #we sample random datas so that SGD doesnt run into local minimum
        x_data, y_data = x_data[indices], y_data[indices]
        for i in range(0, m, batch_size):
            x_batch = x_data[i:i+batch_size]    #slicing data, the batch of x contains x[i] and x[i+1]
            y_batch = y_data[i:i+batch_size]


def reLu(result):
    return max(0,result)