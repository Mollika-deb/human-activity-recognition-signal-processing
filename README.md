# Human Activity Recognition using Wearable Sensor Data

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![Signal Processing](https://img.shields.io/badge/Domain-Signal%20Processing-green.svg)
![Machine Learning](https://img.shields.io/badge/Application-Human%20Activity%20Recognition-orange.svg)

---

## Project Overview
This project implements a **Human Activity Recognition (HAR) system** using multi-sensor wearable data from **wrist and thigh accelerometers**.

The system combines:
- Advanced **signal processing**
- Robust **feature extraction**
- Multi-sensor **data fusion**

to enable accurate classification of physical activities.

---

## Key Features

### Multi-Sensor Data
- Wrist and thigh accelerometer signals  
- 6-axis motion data (x, y, z for both sensors)

### Signal Processing
- Noise filtering and smoothing  
- Gravity vs movement separation (low-pass filtering)  
- Timestamp correction and sampling rate estimation  

### Feature Engineering
Extracted features include:
- **Statistical features** (mean, std, variance, range)
- **Frequency-domain features** (FFT, dominant frequency, spectral energy)
- **Signal dynamics** (zero-crossings)
- **Trend features** (polynomial slope)
- **Correlation features** (inter-axis and inter-sensor relationships)

### Evaluation Tools
- ROC curve computation  
- Multi-class performance analysis  

---
##  Methodology

### 1. Data Loading
- Structured loading of multi-user activity datasets  
- Separation of wrist and thigh sensor data  

### 2. Preprocessing
- Timestamp correction  
- Signal normalization  
- Sampling frequency estimation  

### 3. Feature Extraction
- Gravity and motion separation using filtering  
- Multi-domain feature extraction  
- Feature normalization  

### 4. Analysis & Evaluation
- Feature-based activity representation  
- ROC curve analysis for performance evaluation  

---

## Results
- Effective representation of human activities using sensor data  
- Robust feature extraction across multiple domains  
- Improved discrimination between activities  

---

##  Challenges
- Sensor noise and inconsistencies  
- Activity overlap in feature space  
- Parameter tuning for filtering and feature extraction
