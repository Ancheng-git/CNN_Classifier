# Handwritten Digit Recognition with CNN in Keras
A computer vision deep learning pipeline that trains a Convolutional Neural Network (CNN) using Keras and TensorFlow to classify handwritten digits from the MNIST dataset.

## Overview

This project implements an end-to-end image classification workflow on the classic MNIST dataset (60,000 training images, 10,000 test images). The pipeline preprocesses raw 28 X 28 grayscale pixel data, constructs a multi-layer deep convolutional neural network with batch normalization and global pooling, and trains an efficient digit recognition model.

## Key Features

Data Preprocessing & Normalization: Rescales 8-bit integer pixel intensities (0-255) to floating-point values between 0 and 1, and reshapes input tensors into 4D arrays (N, 28, 28, 1) for 2D convolutions.

Data Visualization: Inspects pixel arrays and labels using Seaborn heatmaps and Matplotlib subplot grids.

Four sequential convolutional blocks with increasing filter depths (16, 32, 64, and 128 filters of size 3 X 3), each paired with Batch Normalization and ReLU activations.  

A Global Average Pooling 2D layer to reduce spatial dimensions and minimize parameter count.

A final Dense output layer (width 10) producing raw class logits.

Optimization & Performance: Compiled with Stochastic Gradient Descent (SGD, learning rate 0.1) and SparseCategoricalCrossentropy loss, achieving ~94.1% test accuracy (loss ~0.203) in just 1 training epoch.

## Tech Stack

Language: Python

Deep Learning Framework: TensorFlow / Keras (Sequential, Conv2D, BatchNormalization, ReLU, GlobalAveragePooling2D, Dense)

Data Processing & Utilities: NumPy, Math, Time

Visualization: Matplotlib, Seaborn
