# ML-Based Beamforming Prediction System

A comprehensive deep learning project for predicting optimal beamforming vectors and managing base station (BS) handovers in 5G/6G MIMO networks, using the DeepMIMO dataset.

## Table of Contents
1. [Project Overview](#project-overview)
2. [Key Concepts](#key-concepts)
    - [Beamforming](#beamforming)
    - [DeepMIMO Dataset](#deepmimo-dataset)
    - [Channel State Information (CSI)](#channel-state-information-csi)
3. [Architecture and Components](#architecture-and-components)
    - [1. Single Station Beamforming](#1-single-station-beamforming)
    - [2. Multiple Base Station Beamforming & Handover](#2-multiple-base-station-beamforming--handover)
    - [3. Interactive Web Dashboard](#3-interactive-web-dashboard)
4. [Dataset & Scenarios](#dataset--scenarios)
5. [Deep Learning Models](#deep-learning-models)
6. [Installation & Setup](#installation--setup)
7. [Running the Application](#running-the-application)

---

## Project Overview

This project explores the use of machine learning (specifically Convolutional Neural Networks) to predict the best predictive beam array for users based on their Channel State Information (CSI). It tackles two primary challenges in modern wireless communication:
1. **Beam Selection:** Reducing the vast overhead of exhaustive beam sweeping scenarios by predicting the optimal beam directly from the CSI. 
2. **Base Station Handover:** Intelligently associating a user to the base station providing the maximum signal gain and detecting connection dead zones (shadowing) in multi-BS environments.

The project features a **Flask-based interactive dashboard** where users can visualize the coverage area, view the real-time calculated beam weights, compare ground truth with ML predictions, and trace simulated RF paths.

---

## Key Concepts

### Beamforming
In Massive MIMO networks, base stations use an array of antennas to focus the wireless signal in a specific direction (a "beam") toward the receiving user. Instead of a 360-degree broadcast, beamforming drastically increases signal quality and minimizes interference. To do this, the BS applies specific phase shifts (weights) to each antenna, derived here from a DFT (Discrete Fourier Transform) Codebook.

### DeepMIMO Dataset
We utilize the [DeepMIMO](https://deepmimo.net/) dataset simulator, which provides realistic channel generation using ray-tracing data from different predefined city/campus scenarios (e.g., ASU Campus, San Francisco). It provides millimeter-wave (mmWave) and massive MIMO CSI data which realistically simulates path loss, Line-of-Sight (LoS), and shadowing.

### Channel State Information (CSI)
CSI represents how a wireless signal propagates from the transmitter to the receiver, capturing the effects of scattering, fading, and power decay with distance. We extract the complex CSI matrices, normalize them, and split them into separate real and imaginary channels to feed into our Convolutional Neural Networks.

---

## Architecture and Components

The system is structured in three progressive stages, evolving from a single proof-of-concept into a fully interactive Multi-BS deployed application.

### 1. Single Station Beamforming
**(File: `single_station_beamforming.py`)**

A proof-of-concept demonstrating how to predict the best beam out of 16 possible directions for a single base station (in the `asu_campus_3p5` scenario). 
* **Data Processing:** Squeezes the channel metrics and separates the real and imaginary components into a 2-channel tensor. Normalizes the data to prevent vanishing gradients.
* **Label Generation:** Computes the optimal theoretical power ($|h^H \cdot w|^2$) for all 16 beams in the codebook and assigns the highest-power beam index as the Ground Truth label.
* **Model:** A 1D Convolutional Neural Network (CNN) that predicts a 16-class softmax output corresponding to the beam index. 
* **Evaluation:** Evaluates top-1 and top-3 accuracy, and charts a polynomial regression curve of model confidence. Also computes the "Beamforming Efficiency," which measures how closely the ML-predicted beam's gain shadows the optimal theoretical gain.

### 2. Multiple Base Station Beamforming & Handover
**(File: `multiple_base_station_beamforming.py`)**

Scales the solution to a 3-Base-Station environment set in San Francisco (`city_16_sanfrancisco_3p5`).
* **Independent Agents:** Trains three independent 2D CNN models, one for each base station. These models use L2 regularization, Batch Normalization, and Dropout layers for robust generalization.
* **Global Handover Logic:** Combines the predictions of all three Base Stations. The logic evaluates the power output from the predicted beams of all three models for a given user.
* **Dead Zone Detection:** If the maximum power across all models falls below a minimum threshold (`1e-12`), the system flags the user as out of coverage (Dead Zone). Otherwise, the user is mapped to the base station providing the maximum power gain.
* **Visualization:** Plots a 2D color-coded map showing zones of BS1, BS2, BS3 coverage, and "No Coverage" gray zones. 

### 3. Interactive Web Dashboard
**(File: `app.py`)**

A Flask application integrating the multi-BS environment and trained Deep Learning models into a user-friendly UI.
* **Caching Engine:** Uses `.npz` caching for rapid loading of computed channels, avoiding rigorous CSI recomputation on every app startup.
* **`/inputs`**: Displays dynamic data for the generated DFT Codebook beams (Angles, Antenna Phase Shifts, complex weights).
* **`/analytics`**: Shows analytical comparisons of Base Station efficiencies, Top-1, and Top-3 accuracy metrics.
* **`/compare`**: Selects random users from the matrix and displays a side-by-side comparison of the ML-predicted beam vs. the ground truth theoretically required beam.
* **`/predict`**: The heart of the interactive app—a REST API endpoint representing a user clicking on a coordinate on the map. The backend:
  1. Finds the closest user in the DeepMIMO matrix.
  2. Runs inference using all 3 trained local Keras models simultaneously.
  3. Calculates predicted gain and connects the simulated user to the BS with the highest gain.
  4. Returns the signal connection status ("Connected", "Shadowed", or "No Service").

---

## Dataset & Scenarios

The configurations utilize an 8x1 antenna array configuration (8 Antennas, 16 Codebook Beams/Angles). 
* **`asu_campus_3p5`:** A localized single-BS campus dataset.
* **`city_16_sanfrancisco_3p5`:** A wider multi-region dataset with obstacles, buildings, and simulated ray-trace blockages used for the final application. Frequency: 3.5 GHz.

---

## How the AI Model Works (Simply Explained)

At its core, this project uses an AI technique called **Convolutional Neural Networks (CNNs)** to figure out the best way to point a signal beam at a user. Here is the step-by-step breakdown of how our AI "brain" works:

### 1. Understanding the Signal "Fingerprint" (CSI)
When a device communicates with a 5G/6G tower, the signal bounces off buildings, trees, and cars, creating a unique pattern called **Channel State Information (CSI)**. Think of CSI as a unique "fingerprint" of the user's location and the environment around them. Our AI's job is to learn how to read this fingerprint.

### 2. Formatting the Data for AI
Because CSI involves complex mathematics (real and imaginary numbers across 8 individual antennas), we format it into a small grid `(8 antennas x 2 dimensions)`. This allows our CNN—an AI pattern recognizer typically used for analyzing images—to look for hidden patterns in the signal data instead of pixels.

### 3. Training the AI Brains
We train **three separate AI models**, one for each Base Station (Tower) in our simulated San Francisco city. 
- The AI looks at thousands of past signal fingerprints and learns which of the **16 possible antenna beams (directions)** provided the strongest connection. 
- Over time, it learns to instantly predict the correct beam direction just by looking at a new fingerprint. This saves the tower from having to blindly test all directions!

### 4. Smart Handovers (Choosing the Best Tower)
When a user moves throughout the city, they might get a better signal from a different tower. Our system acts as an intelligent network manager:
- It asks all 3 AI models: *"If this user connected to you, which beam would you use and how strong would the signal be?"*
- It compares the answers and automatically hands the user over to the tower with the absolute strongest connection.
- **Dead Zone Detection:** If all 3 towers report a signal that is fundamentally too weak, the system intelligently flags the user as being in a "Dead Zone" (out of coverage) rather than forcing a broken connection.

---

## System Outputs & Visualizations

Below are the outputs generated by our system, demonstrating the environment simulation, beamforming efficiency, and accuracy across base stations:

<br>

<p align="center">
  <img src="static/scenario.png" alt="Scenario Output" width="80%">
</p>

<br>

<p align="center">
  <img src="static/image1.png" alt="Analytics Output 1" width="80%">
</p>

<br>

<p align="center">
  <img src="static/image2.png" alt="Analytics Output 2" width="80%">
</p>

---

## Installation & Setup

1. **Clone the repository and enter the directory**:
   ```bash
   git clone <repository_url>
   cd dmc_pbl
   ```

2. **Create a Virtual Environment (Optional but recommended)**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Required packages include `tensorflow`, `keras`, `deepmimo`, `Flask`, `numpy`, `scikit-learn`, `pandas`, `matplotlib`.*

---

## Running the Application

**Step 1: Train/Download Models (If models aren't present in `/models`)**
Run the multi-BS script. (Note: Downloading the DeepMIMO dataset and training 3 models may take some time depending on your hardware).
```bash
python models/multiple_base_station_beamforming.py
```
*Ensure the generated `.keras` models are placed inside a `models/` directory in the root folder so the Flask app can find them.*

**Step 2: Run the Web Dashboard**
```bash
python app.py
```
* On the first run, the app will generate the `channels_cache.npz` file, preventing the need to re-compute raw physics datasets on subsequent reboots.
* Once the server starts, open your browser to [http://127.0.0.1:5000](http://127.0.0.1:5000) to access the interactive web interface.
