from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf
import deepmimo as dm
import os
import json

app = Flask(__name__)

# --- CONFIG ---
SCENARIO = "city_16_sanfrancisco_3p5"
CACHE_FILE = "channels_cache.npz"
THRESHOLD = 1e-12 

# --- 1. Load Data & Cache ---
print("Loading DeepMIMO Dataset...")
dataset = dm.load(SCENARIO)

if os.path.exists(CACHE_FILE):
    print("Loading Channels from Cache...")
    cache = np.load(CACHE_FILE)
    for i in range(len(dataset)): 
        dataset[i].channel = cache[f'bs_{i}']
else:
    print("Computing Channels (This may take a moment)...")
    ch_params = dm.ChannelParameters()
    ch_params.bs_antenna.shape = [8, 1] 
    dataset.compute_channels(ch_params)
    np.savez_compressed(CACHE_FILE, **{f'bs_{i}': dataset[i].channel for i in range(len(dataset))})

# --- 2. Load Models ---
print("Loading Keras Models...")
models = {}
try:
    # Logic: Dataset[0] -> BS_3, Dataset[1] -> BS_2, Dataset[2] -> BS_1
    models[0] = tf.keras.models.load_model('./models/san_fran_BS_3_model.keras') 
    models[1] = tf.keras.models.load_model('./models/san_fran_BS_2_model.keras') 
    models[2] = tf.keras.models.load_model('./models/san_fran_BS_1_model.keras') 
    print("Models Loaded Successfully.")
except OSError:
    print("WARNING: Models not found in /models directory. Predictions will fail.")

# --- 3. Codebook Generation ---
def get_codebook(n_ant=8, n_beams=16):
    cb = np.zeros((n_ant, n_beams), dtype=complex)
    for q in range(n_beams):
        cb[:, q] = np.exp(-1j * 2 * np.pi * q * np.arange(n_ant) / n_beams) / np.sqrt(n_ant)
    return cb
CODEBOOK = get_codebook()

# --- ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/inputs')
def inputs_page():
    # Fix: Use 'rx_pos' instead of 'user'
    num_users = dataset[0].rx_pos.shape[0]
    
    params = {
        "Scenario": SCENARIO,
        "Frequency": "3.5 GHz",
        "Bandwidth": "500 MHz",
        "Antennas": 8,
        "BS_Count": 3,
        "Users": num_users,
        "Beams": 16
    }

    # Generate Dynamic Data for ALL 16 Beams
    all_beams = []
    for b_idx in range(16): 
        w_vec = CODEBOOK[:, b_idx]
        
        # Calculate Steering Angle (Approx for DFT)
        angle_deg = (b_idx - 7.5) * (180 / 16) 
        
        weights_data = []
        for ant_i, val in enumerate(w_vec):
            phase_deg = np.angle(val, deg=True)
            hue = int(phase_deg + 180) 
            
            weights_data.append({
                "id": ant_i + 1,
                "val": f"{np.abs(val):.2f}",
                "phase": f"{phase_deg:.0f}°",
                "color": f"hsl({hue}, 70%, 50%)" 
            })

        beam_data = {
            "id": b_idx,
            "angle": f"{angle_deg:.1f}",
            "weights": weights_data
        }
        all_beams.append(beam_data)

    return render_template('inputs.html', params=params, beams=all_beams)

@app.route('/analytics')
def analytics_page():
    # Hardcoded stats for display
    stats = [
        {"name": "BS 3 (Dataset 0)", "top1": "95.85%", "top3": "99.93%", "eff": "96.92%"},
        {"name": "BS 2 (Dataset 1)", "top1": "97.85%", "top3": "99.90%", "eff": "99.54%"},
        {"name": "BS 1 (Dataset 2)", "top1": " 97.27%", "top3": "99.89%", "eff": "99.83%"}
    ]
    return render_template('analytics.html', stats=stats)

@app.route('/compare')
def compare_page():
    samples = []
    
    # Fix: Use 'rx_pos' here instead of 'user'
    num_users = dataset[0].rx_pos.shape[0] 
    
    # Select 10 random users
    indices = np.random.choice(num_users, 10, replace=False)
    
    for idx in indices:
        # Get coordinates for display
        coords = dataset[0].rx_pos[idx]
        
        # 1. Prediction (Using Model 0 / BS 3)
        h = dataset[0].channel[idx].squeeze()
        X_in = np.stack([np.real(h), np.imag(h)], axis=-1)
        norm_factor = np.max(np.abs(X_in)) + 1e-9
        X_in = (X_in / norm_factor)[np.newaxis, ..., np.newaxis]
        
        pred_probs = models[0].predict(X_in, verbose=0)
        pred_beam = np.argmax(pred_probs)
        
        # 2. Ground Truth
        powers = np.abs(np.conj(h) @ CODEBOOK)**2
        true_beam = np.argmax(powers)
        
        # 3. Check Match
        match = "✅ Match" if pred_beam == true_beam else "❌ Mismatch"
        
        samples.append({
            "user_id": int(idx),
            "coords": f"({coords[0]:.1f}, {coords[1]:.1f})",
            "ground_truth_bs": f"Beam {true_beam}",
            "predicted_bs": f"Beam {pred_beam}", 
            "match": match
        })
        
    return render_template('compare.html', samples=samples)

# --- EDITED PREDICT FUNCTION ---
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    
    # We rely on Dataset[0] (BS3) for the grid boundaries
    user_coords = dataset[0].rx_pos
    min_x, max_x = np.min(user_coords[:, 0]), np.max(user_coords[:, 0])
    max_y, min_y = np.min(user_coords[:, 1]), np.max(user_coords[:, 1]) 
    
    # Handle normalized (0-1) coordinates from the 2D map click
    if 'x' in data and data['x'] <= 1.0: 
        norm_x, norm_y = data['x'], data['y']
        target_x = min_x + (norm_x * (max_x - min_x))
        target_y = min_y + (norm_y * (max_y - min_y))
    else:
        # Fallback to direct meter input (for API testing)
        target_x, target_y = data.get('x', min_x), data.get('y', min_y)

    # Find Closest User
    dists = np.linalg.norm(user_coords[:, :2] - [target_x, target_y], axis=1)
    u_idx = np.argmin(dists)
    
    user_real_pos = dataset[0].rx_pos[u_idx]
    
    results = []
    powers = []
    gains = []  # List to store gains for winner selection
    bs_locations = {} # For Frontend Ray Tracing
    
    for i in range(3):
        h = dataset[i].channel[u_idx].squeeze()
        h_power = np.linalg.norm(h)**2
        
        X_in = np.stack([np.real(h), np.imag(h)], axis=-1)
        norm_factor = np.max(np.abs(X_in)) + 1e-9
        X_in = (X_in / norm_factor)[np.newaxis, ..., np.newaxis]
        
        pred_probs = models[i].predict(X_in, verbose=0)
        pred_beam_idx = np.argmax(pred_probs)
        w = CODEBOOK[:, pred_beam_idx]
        
        # Power Calculation
        p_val = np.abs(np.vdot(h, w))**2
        powers.append(p_val)
        
        # Gain Calculation (The Formula You Requested)
        gain_db = 10 * np.log10(p_val / (h_power + 1e-12) + 1e-12)
        gains.append(gain_db)
        
        bs_display_name = f"BS {3-i}"
        
        # Save BS Position for Frontend
        bs_pos = dataset[i].tx_pos[0]
        bs_locations[bs_display_name] = {'x': float(bs_pos[0]), 'y': float(bs_pos[1])}
        
        results.append({
            'bs_id': i,
            'bs_name': bs_display_name,
            'beam_idx': int(pred_beam_idx),
            'gain': round(float(gain_db), 2),
            'bs_coords': dataset[i].tx_pos[0].tolist(),
            'status': "Connected" if p_val > THRESHOLD else "Shadowed",
            'weights': [f"{np.abs(v):.2f}∠{np.angle(v, deg=True):.0f}°" for v in w] if p_val > THRESHOLD else []
        })

    # --- CHANGED SELECTION LOGIC ---
    # 1. Determine "Winner" based on best Gain (Efficiency) to match UI
    # We select the BS with the highest Gain dB (e.g., -0.09 > -0.33)
    best_bs_idx = np.argmax(gains) 
    
    # 2. Coverage Logic (Remains UNCHANGED)
    # Uses Raw Power to determine if we are in a building/dead zone
    max_p = max(powers)
    
    status = "Connected"
    if max_p < THRESHOLD:
        status = "No Service"
        best_bs_idx = -1

    return jsonify({
        'user_pos': user_real_pos.tolist(), # Real meters of snapped user
        'best_bs_index': int(best_bs_idx),
        'best_bs_name': f"BS {3 - best_bs_idx}" if best_bs_idx != -1 else "None",
        'status': status,
        'predictions': results,
        'bs_locations': bs_locations,
        'bounds': {'min_x': float(min_x), 'max_x': float(max_x), 'min_y': float(min_y), 'max_y': float(max_y)}
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)