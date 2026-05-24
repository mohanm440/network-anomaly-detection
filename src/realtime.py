"""
realtime.py — Real-time network anomaly detection.

Two modes:
  1. Simulated traffic  — random feature vectors (no NIC needed)
  2. Live capture       — real packets via scapy + feature_extractor
"""

import numpy as np
import torch
import pickle
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from autoencoder import Autoencoder, get_reconstruction_errors, predict as ae_predict
from classifier import predict as clf_predict
from explainer import explain_batch

# ─────────────────────────────────────────────
# 1. LOAD ALL MODELS
# ─────────────────────────────────────────────
def load_models(model_dir='models'):
    print("Loading models...")

    checkpoint = torch.load(f'{model_dir}/autoencoder.pt', weights_only=False)
    ae_model = Autoencoder(checkpoint['input_dim'])
    ae_model.load_state_dict(checkpoint['model_state'])
    ae_model.eval()
    threshold = checkpoint['threshold']

    with open(f'{model_dir}/classifier.pkl', 'rb') as f:
        clf_model = pickle.load(f)
    with open(f'{model_dir}/explainer.pkl', 'rb') as f:
        explainer = pickle.load(f)
    with open(f'{model_dir}/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open(f'{model_dir}/hybrid_config.pkl', 'rb') as f:
        config = pickle.load(f)

    # Load feature column names (new — may not exist in older model versions)
    feature_cols_path = f'{model_dir}/feature_columns.pkl'
    if os.path.exists(feature_cols_path):
        with open(feature_cols_path, 'rb') as f:
            feature_names = pickle.load(f)
    else:
        n = scaler.n_features_in_
        feature_names = [f'Feature_{i}' for i in range(n)]

    print("All models loaded successfully!")
    return ae_model, threshold, clf_model, explainer, scaler, config, feature_names


# ─────────────────────────────────────────────
# 2. PROCESS ONE BATCH (shared by both modes)
# ─────────────────────────────────────────────
def process_batch(batch_raw, ae_model, threshold, clf_model,
                  explainer, scaler, config, feature_names):
    """Scale → detect → explain one batch of traffic vectors."""

    batch_scaled = scaler.transform(batch_raw)

    errors    = get_reconstruction_errors(ae_model, batch_scaled)
    ae_preds  = ae_predict(errors, threshold)
    clf_preds = clf_predict(clf_model, batch_scaled)

    mode = config.get('mode', 'union')
    hybrid_preds = np.maximum(ae_preds, clf_preds) if mode == 'union' \
                   else np.minimum(ae_preds, clf_preds)

    flagged_idx  = np.where(hybrid_preds == 1)[0]
    explanations = {}
    if len(flagged_idx) > 0:
        flagged_data = batch_scaled[flagged_idx]
        exps = explain_batch(explainer, flagged_data,
                             feature_names=feature_names, top_n=3)
        for i, idx in enumerate(flagged_idx):
            explanations[idx] = exps[i]

    results = []
    for i in range(len(batch_raw)):
        results.append({
            'sample_id':   i,
            'ae_pred':     int(ae_preds[i]),
            'clf_pred':    int(clf_preds[i]),
            'hybrid_pred': int(hybrid_preds[i]),
            'recon_error': float(errors[i]),
            'status':      'ATTACK' if hybrid_preds[i] == 1 else 'normal',
            'explanation': explanations.get(i, [])
        })
    return results


# ─────────────────────────────────────────────
# 3. SIMULATED TRAFFIC
# ─────────────────────────────────────────────
def simulate_traffic(n_samples=1, n_features=10, attack_prob=0.3):
    """Generate fake network traffic vectors for testing."""
    samples = np.random.rand(n_samples, n_features)
    for i in range(n_samples):
        if np.random.rand() < attack_prob:
            samples[i] += np.random.rand(n_features) * 2
    return samples


def print_result(result, packet_num):
    status = result['status']
    marker = '!!! ATTACK DETECTED !!!' if status == 'ATTACK' else 'OK - Normal traffic'
    print(f"\nPacket #{packet_num:04d} | {marker}")
    print(f"  Autoencoder : {'ATTACK' if result['ae_pred'] else 'normal'}")
    print(f"  XGBoost     : {'ATTACK' if result['clf_pred'] else 'normal'}")
    print(f"  Recon Error : {result['recon_error']:.6f}")
    if result['explanation']:
        print("  Why flagged:")
        for f in result['explanation']:
            bar = '+' if f['shap'] > 0 else '-'
            print(f"    [{bar}] {f['feature']}: SHAP={f['shap']:.4f}")


def run_simulated(n_rounds=10, delay=0.5):
    """Simulate real-time detection using random feature vectors."""
    print("\n" + "=" * 55)
    print("  SIMULATED REAL-TIME DETECTION — RUNNING")
    print("=" * 55)

    ae_model, threshold, clf_model, explainer, scaler, config, feature_names \
        = load_models()
    n_features = scaler.n_features_in_
    attack_count = normal_count = 0

    for rnd in range(1, n_rounds + 1):
        packet_raw = simulate_traffic(n_samples=1, n_features=n_features, attack_prob=0.4)
        results = process_batch(packet_raw, ae_model, threshold,
                                clf_model, explainer, scaler, config, feature_names)
        for result in results:
            print_result(result, rnd)
            if result['hybrid_pred'] == 1:
                attack_count += 1
            else:
                normal_count += 1
        time.sleep(delay)

    total = attack_count + normal_count
    print("\n" + "=" * 55)
    print("  DETECTION SUMMARY")
    print("=" * 55)
    print(f"  Total packets : {total}")
    print(f"  Normal        : {normal_count}")
    print(f"  Attacks       : {attack_count}")
    print(f"  Attack rate   : {attack_count/total*100:.1f}%")
    print("=" * 55)


# ─────────────────────────────────────────────
# 4. LIVE CAPTURE MODE
# ─────────────────────────────────────────────
def run_live_capture(interface=None, duration=60.0, model_dir='models'):
    """
    Capture real packets from a NIC, extract features, and run detection.

    Parameters
    ----------
    interface : str  — NIC name. None = auto-detect.
    duration  : float — total capture time in seconds.
    model_dir : str  — path to the models folder.
    """
    # Import live modules (only needed here)
    try:
        from capture import capture_flows, get_default_interface, list_interfaces
        from feature_extractor import extract_features, align_to_model
    except ImportError as e:
        print(f"[ERROR] Could not import capture/feature_extractor modules: {e}")
        return

    print("\n" + "=" * 55)
    print("  LIVE NETWORK ANOMALY DETECTION — STARTING")
    print("=" * 55)

    ae_model, threshold, clf_model, explainer, scaler, config, feature_names \
        = load_models(model_dir)

    feature_cols_path = os.path.join(model_dir, 'feature_columns.pkl')
    flow_count = [0]
    attack_count = [0]

    def on_flow_ready(key, packets):
        """Called by capture.py when a flow is complete."""
        try:
            feat_dict = extract_features(key, packets)
            if not feat_dict:
                return
            X = align_to_model(feat_dict, feature_cols_path)

            results = process_batch(X, ae_model, threshold,
                                    clf_model, explainer, scaler, config, feature_names)
            flow_count[0] += 1
            for r in results:
                src, dst, sp, dp, proto = key
                proto_name = {6: 'TCP', 17: 'UDP', 1: 'ICMP'}.get(proto, str(proto))
                status_str = '🔴 ATTACK' if r['hybrid_pred'] == 1 else '🟢 normal'
                print(f"  Flow #{flow_count[0]:04d} | {src}:{sp} → {dst}:{dp} "
                      f"[{proto_name}] | {status_str} | "
                      f"err={r['recon_error']:.5f} | pkts={len(packets)}")
                if r['hybrid_pred'] == 1:
                    attack_count[0] += 1
                    if r['explanation']:
                        for f in r['explanation']:
                            bar = '+' if f['shap'] > 0 else '-'
                            print(f"    [{bar}] {f['feature']}: SHAP={f['shap']:.4f}")
        except Exception as e:
            print(f"  [WARN] Error processing flow {key}: {e}")

    if interface is None:
        interface = get_default_interface()
    print(f"  Interface : {interface}")
    print(f"  Duration  : {duration}s")
    print("  Waiting for traffic...\n")

    try:
        capture_flows(
            interface=interface,
            duration=duration,
            flow_timeout=5.0,
            max_packets_per_flow=100,
            on_flow_ready=on_flow_ready,
            verbose=False
        )
    except PermissionError:
        print("\n[ERROR] Permission denied. Run this script as Administrator (Windows) or with sudo (Linux/macOS).")
        return
    except RuntimeError as e:
        print(f"\n[ERROR] {e}")
        return

    total = flow_count[0]
    print("\n" + "=" * 55)
    print("  LIVE DETECTION SUMMARY")
    print("=" * 55)
    print(f"  Total flows  : {total}")
    print(f"  Attack flows : {attack_count[0]}")
    if total > 0:
        print(f"  Attack rate  : {attack_count[0]/total*100:.1f}%")
    print("=" * 55)


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Network Anomaly Detection — Real-Time')
    parser.add_argument('--mode', choices=['simulate', 'live'], default='simulate',
                        help='simulate = random data, live = real NIC capture')
    parser.add_argument('--interface', default=None, help='NIC name for live mode')
    parser.add_argument('--duration', type=float, default=60.0, help='Capture duration (seconds)')
    parser.add_argument('--rounds', type=int, default=10, help='Rounds for simulate mode')
    args = parser.parse_args()

    if args.mode == 'live':
        run_live_capture(interface=args.interface, duration=args.duration)
    else:
        run_simulated(n_rounds=args.rounds, delay=0.3)