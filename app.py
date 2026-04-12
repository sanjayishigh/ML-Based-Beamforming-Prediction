from flask import Flask, render_template, request, jsonify
import numpy as np
import ai_edge_litert.interpreter as tflite
import os

app = Flask(__name__)

# --- CONFIG ---
SCENARIO = "city_16_sanfrancisco_3p5"
LIGHT_CACHE_FILE = "light_cache.npz"
THRESHOLD = 1e-12 

# --- 1. Load Data & Cache ---
print("Loading Lightweight Channels and Positions Cache...")
try:
    cache = np.load(LIGHT_CACHE_FILE)
    # We'll create a dictionary-like object to mimic the dataset[i] access
    class MockDataset:
        def __init__(self, idx, cache):
            self.channel = cache[f'bs_{idx}']
            self.tx_pos = cache[f'bs_{idx}_tx_pos']
            self.rx_pos = cache[f'bs_{idx}_rx_pos']

    dataset = {i: MockDataset(i, cache) for i in range(3)}
except Exception as e:
    print(f"Error loading {LIGHT_CACHE_FILE}: {e}")
    # Provide dummy fallback just in case to prevent crashing
    dataset = None

# --- 2. Load Models (TFLite) ---
print("Loading TFLite Models...")
models = {}
def load_tflite_model(model_path):
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    def predict(X_in):
        X_in = X_in.astype(np.float32)
        interpreter.set_tensor(input_details[0]['index'], X_in)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        return output_data
        
    return predict

try:
    models[0] = load_tflite_model('./models/san_fran_BS_3_model.tflite') 
    models[1] = load_tflite_model('./models/san_fran_BS_2_model.tflite') 
    models[2] = load_tflite_model('./models/san_fran_BS_1_model.tflite') 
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
    num_users = dataset[0].rx_pos.shape[0] if dataset else 0
    
    params = {
        "Scenario": SCENARIO,
        "Frequency": "3.5 GHz",
        "Bandwidth": "500 MHz",
        "Antennas": 8,
        "BS_Count": 3,
        "Users": num_users,
        "Beams": 16
    }

    all_beams = []
    for b_idx in range(16): 
        w_vec = CODEBOOK[:, b_idx]
        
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
    stats = [
        {"name": "BS 3 (Dataset 0)", "top1": "95.85%", "top3": "99.93%", "eff": "96.92%"},
        {"name": "BS 2 (Dataset 1)", "top1": "97.85%", "top3": "99.90%", "eff": "99.54%"},
        {"name": "BS 1 (Dataset 2)", "top1": " 97.27%", "top3": "99.89%", "eff": "99.83%"}
    ]
    return render_template('analytics.html', stats=stats)

@app.route('/compare')
def compare_page():
    samples = []
    
    if not dataset: return render_template('compare.html', samples=[])
    
    num_users = dataset[0].rx_pos.shape[0] 
    indices = np.random.choice(num_users, 10, replace=False)
    
    for idx in indices:
        coords = dataset[0].rx_pos[idx]
        
        h = dataset[0].channel[idx].squeeze()
        X_in = np.stack([np.real(h), np.imag(h)], axis=-1)
        norm_factor = np.max(np.abs(X_in)) + 1e-9
        X_in = (X_in / norm_factor)[np.newaxis, ..., np.newaxis]
        
        pred_probs = models[0](X_in)
        pred_beam = np.argmax(pred_probs)
        
        powers = np.abs(np.conj(h) @ CODEBOOK)**2
        true_beam = np.argmax(powers)
        
        match = "✅ Match" if pred_beam == true_beam else "❌ Mismatch"
        
        samples.append({
            "user_id": int(idx),
            "coords": f"({coords[0]:.1f}, {coords[1]:.1f})",
            "ground_truth_bs": f"Beam {true_beam}",
            "predicted_bs": f"Beam {pred_beam}", 
            "match": match
        })
        
    return render_template('compare.html', samples=samples)

@app.route('/predict', methods=['POST'])
def predict():
    if not dataset:
        return jsonify({
            "error": "Dataset not loaded. Add light_cache.npz to the deployment (see create_light_cache.py).",
        }), 503
    if not all(i in models for i in (0, 1, 2)):
        return jsonify({
            "error": "TFLite models missing under ./models/.",
        }), 503
    
    data = request.json
    
    user_coords = dataset[0].rx_pos
    min_x, max_x = np.min(user_coords[:, 0]), np.max(user_coords[:, 0])
    max_y, min_y = np.min(user_coords[:, 1]), np.max(user_coords[:, 1]) 
    
    if 'x' in data and data['x'] <= 1.0: 
        norm_x, norm_y = data['x'], data['y']
        target_x = min_x + (norm_x * (max_x - min_x))
        target_y = min_y + (norm_y * (max_y - min_y))
    else:
        target_x, target_y = data.get('x', min_x), data.get('y', min_y)

    dists = np.linalg.norm(user_coords[:, :2] - [target_x, target_y], axis=1)
    u_idx = np.argmin(dists)
    
    user_real_pos = dataset[0].rx_pos[u_idx]
    
    results = []
    powers = []
    gains = []  
    bs_locations = {} 
    
    for i in range(3):
        h = dataset[i].channel[u_idx].squeeze()
        h_power = np.linalg.norm(h)**2
        
        X_in = np.stack([np.real(h), np.imag(h)], axis=-1)
        norm_factor = np.max(np.abs(X_in)) + 1e-9
        X_in = (X_in / norm_factor)[np.newaxis, ..., np.newaxis]
        
        pred_probs = models[i](X_in)
        pred_beam_idx = np.argmax(pred_probs)
        w = CODEBOOK[:, pred_beam_idx]
        
        p_val = np.abs(np.vdot(h, w))**2
        powers.append(p_val)
        
        gain_db = 10 * np.log10(p_val / (h_power + 1e-12) + 1e-12)
        gains.append(gain_db)
        
        bs_display_name = f"BS {3-i}"
        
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

    best_bs_idx = np.argmax(gains) 
    max_p = max(powers)
    
    status = "Connected"
    if max_p < THRESHOLD:
        status = "No Service"
        best_bs_idx = -1

    return jsonify({
        'user_pos': user_real_pos.tolist(),
        'best_bs_index': int(best_bs_idx),
        'best_bs_name': f"BS {3 - best_bs_idx}" if best_bs_idx != -1 else "None",
        'status': status,
        'predictions': results,
        'bs_locations': bs_locations,
        'bounds': {'min_x': float(min_x), 'max_x': float(max_x), 'min_y': float(min_y), 'max_y': float(max_y)}
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)