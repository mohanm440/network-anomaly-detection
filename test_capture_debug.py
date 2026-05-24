import sys
import os
import time
import threading
import pandas as pd
import numpy as np
import torch
import pickle

# Add src to path
sys.path.append('c:/network-anomaly-detection/src')

try:
    from capture import capture_flows, list_interfaces, get_default_interface
    from feature_extractor import extract_features, align_to_model
    from autoencoder import Autoencoder, get_reconstruction_errors, predict as ae_predict
    from classifier import predict as clf_predict
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

def load_models():
    models_dir = 'c:/network-anomaly-detection/models'
    checkpoint = torch.load(f'{models_dir}/autoencoder.pt', weights_only=False)
    ae_model   = Autoencoder(checkpoint['input_dim'])
    ae_model.load_state_dict(checkpoint['model_state'])
    ae_model.eval()
    threshold  = checkpoint['threshold']

    with open(f'{models_dir}/classifier.pkl', 'rb') as f:
        clf_model = pickle.load(f)
    with open(f'{models_dir}/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open(f'{models_dir}/hybrid_config.pkl', 'rb') as f:
        config = pickle.load(f)
    
    if os.path.exists(f'{models_dir}/feature_columns.pkl'):
        with open(f'{models_dir}/feature_columns.pkl', 'rb') as f:
            feature_names = pickle.load(f)
    else:
        n = scaler.n_features_in_
        feature_names = [f'Feature_{i}' for i in range(n)]

    return ae_model, threshold, clf_model, scaler, config, feature_names

def process(batch_raw, ae_model, threshold, clf_model, scaler, config, feature_names):
    batch_scaled = scaler.transform(batch_raw)
    n = batch_scaled.shape[1]
    
    errors    = get_reconstruction_errors(ae_model, batch_scaled)
    ae_preds  = ae_predict(errors, threshold)
    clf_preds = clf_predict(clf_model, batch_scaled)
    mode      = config.get('mode', 'union')
    hybrid_preds = np.maximum(ae_preds, clf_preds) if mode == 'union' \
                   else np.minimum(ae_preds, clf_preds)
    
    return hybrid_preds, errors

def on_flow(key, pkts):
    print(f"[{time.ctime()}] on_flow called for {key} with {len(pkts)} packets")
    try:
        feat = extract_features(key, pkts)
        X = align_to_model(feat, 'c:/network-anomaly-detection/models/feature_columns.pkl')
        hp, errs = process(X, ae_model, threshold, clf_model, scaler, config, feature_names)
        print(f"  [SUCCESS] Detected: {hp[0]}, Error: {errs[0]}")
    except Exception as e:
        print(f"  [ERROR] {e}")

if __name__ == "__main__":
    print("Loading models...")
    ae_model, threshold, clf_model, scaler, config, feature_names = load_models()
    
    ifaces = list_interfaces()
    print(f"Interfaces: {ifaces}")
    
    # Use the one that is likely active or default
    iface = get_default_interface()
    print(f"Using interface: {iface}")
    
    print(f"Starting capture on {iface} for 20 seconds...")
    try:
        # Pass filter=None to see all traffic
        capture_flows(interface=iface, duration=20, on_flow_ready=on_flow, bpf_filter=None)
        print("Capture finished.")
    except Exception as e:
        print(f"Capture error: {e}")
