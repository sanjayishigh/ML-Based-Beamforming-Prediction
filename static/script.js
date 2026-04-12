let mapLayout = {
    paper_bgcolor: '#1e293b',
    plot_bgcolor: '#1e293b',
    showlegend: false,
    margin: {l:0, r:0, t:0, b:0},
    scene: {
        xaxis: {title: '', showgrid: false, zeroline: false, showticklabels: false, visible: false},
        yaxis: {title: '', showgrid: false, zeroline: false, showticklabels: false, visible: false},
        zaxis: {title: '', showgrid: false, zeroline: false, showticklabels: false, visible: false},
        bgcolor: '#1e293b',
        camera: {
            eye: {x: 0.5, y: 0.5, z: 1.5} // Top-down-ish view
        }
    }
};

async function initMap() {
    // 1. Fetch Static Data (Users + BS)
    const response = await fetch('/api/map_data');
    const data = await response.json();

    // Trace 1: User Grid (Grey Dots)
    const userTrace = {
        x: data.users.x,
        y: data.users.y,
        z: data.users.z,
        mode: 'markers',
        type: 'scatter3d',
        marker: { size: 2, color: '#475569', opacity: 0.3 },
        hoverinfo: 'none',
        name: 'User Grid'
    };

    // Trace 2: Base Stations (Red Markers)
    const bsTrace = {
        x: data.bs.map(b => b.x),
        y: data.bs.map(b => b.y),
        z: data.bs.map(b => b.z),
        mode: 'markers+text',
        type: 'scatter3d',
        text: data.bs.map(b => b.label),
        textposition: 'top center',
        marker: { size: 15, color: '#ef4444', symbol: 'diamond', opacity: 1 },
        name: 'Base Stations'
    };

    // Render Initial Map
    Plotly.newPlot('plotly-map', [userTrace, bsTrace], mapLayout);

    // 2. Click Event Listener
    document.getElementById('plotly-map').on('plotly_click', function(data){
        const pt = data.points[0];
        // Only trigger if clicked on User Grid (Trace 0)
        if(pt.curveNumber === 0) {
            handleUserClick(pt.x, pt.y, pt.z);
        }
    });
}

async function handleUserClick(x, y, z) {
    // 1. Show UI Loading
    document.getElementById('status-indicator').innerText = "Calculating Beam...";
    document.getElementById('status-indicator').className = "badge";
    document.getElementById('status-indicator').style.backgroundColor = "#fbbf24"; // Yellow

    // 2. Call API
    const response = await fetch('/api/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({x: x, y: y})
    });
    const res = await response.json();

    // 3. Update 3D Map (Add Ray Tracing)
    updateMapVisuals(res, x, y, z);

    // 4. Update Sidebar UI
    updateSidebar(res);
}

function updateMapVisuals(res, userX, userY, userZ) {
    // Current Map Data
    const graphDiv = document.getElementById('plotly-map');
    
    // Create "Active User" Trace (Bright Green)
    const activeUserTrace = {
        x: [userX], y: [userY], z: [userZ],
        mode: 'markers', type: 'scatter3d',
        marker: { size: 8, color: '#06b6d4', line: {color: '#fff', width: 2} }
    };

    // Create "Ray" Trace (Line from User to Best BS)
    const bestPred = res.predictions[res.best_bs_index];
    const bsCoords = bestPred.bs_coords;

    const rayTrace = {
        x: [userX, bsCoords[0]],
        y: [userY, bsCoords[1]],
        z: [userZ, bsCoords[2]],
        mode: 'lines',
        type: 'scatter3d',
        line: { color: '#10b981', width: 5 } // Green Beam
    };

    // We keep original traces (0 & 1) and delete old dynamic ones if any
    Plotly.deleteTraces(graphDiv, [2, 3]).catch(()=>{}); // Ignore error if they don't exist
    Plotly.addTraces(graphDiv, [activeUserTrace, rayTrace]);
}

function updateSidebar(res) {
    const details = document.getElementById('prediction-details');
    const indicator = document.getElementById('status-indicator');
    
    details.style.display = 'block';
    
    if (res.status === "No Service") {
        indicator.className = "badge disconnected";
        indicator.innerText = "No Coverage";
    } else {
        indicator.className = "badge connected";
        indicator.innerText = "Connected";
    }

    const best = res.predictions[res.best_bs_index];
    document.getElementById('best-bs-name').innerText = best.bs_name;
    document.getElementById('best-beam').innerText = `Index ${best.beam_idx}`;
    document.getElementById('best-gain').innerText = best.gain;

    // List other candidates
    const list = document.getElementById('candidate-list');
    list.innerHTML = '';
    res.predictions.forEach(p => {
        if (p.bs_id !== res.best_bs_index) {
            const li = document.createElement('li');
            li.innerHTML = `${p.bs_name}: ${p.gain} dB (Beam ${p.beam_idx})`;
            list.appendChild(li);
        }
    });
}