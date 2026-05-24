"""
dashboard.py — Streamlit dashboard for Network Anomaly Detection.

Two detection modes:
  • Simulated Traffic  — random feature vectors, no hardware needed
  • Live Capture       — real NIC packets via scapy (requires Npcap on Windows)
"""

import streamlit as st
import numpy as np
import torch
import pickle
import time
import threading
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from autoencoder import Autoencoder, get_reconstruction_errors, predict as ae_predict
from classifier import predict as clf_predict
from explainer import explain_batch

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Network Anomaly Detection",
    page_icon="🛡️",
    layout="wide"
)

# ─────────────────────────────────────────────
# LOAD MODELS (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    checkpoint = torch.load('models/autoencoder.pt', weights_only=False)
    ae_model   = Autoencoder(checkpoint['input_dim'])
    ae_model.load_state_dict(checkpoint['model_state'])
    ae_model.eval()
    threshold  = checkpoint['threshold']

    with open('models/classifier.pkl', 'rb') as f:
        clf_model = pickle.load(f)
    with open('models/explainer.pkl', 'rb') as f:
        explainer = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/hybrid_config.pkl', 'rb') as f:
        config = pickle.load(f)

    # Feature column names (new)
    if os.path.exists('models/feature_columns.pkl'):
        with open('models/feature_columns.pkl', 'rb') as f:
            feature_names = pickle.load(f)
    else:
        n = scaler.n_features_in_
        feature_names = [f'Feature_{i}' for i in range(n)]

    return ae_model, threshold, clf_model, explainer, scaler, config, feature_names


# ─────────────────────────────────────────────
# PROCESS BATCH (shared)
# ─────────────────────────────────────────────
def process(batch_raw, ae_model, threshold, clf_model, explainer, scaler, config, feature_names):
    batch_scaled = scaler.transform(batch_raw)
    n = batch_scaled.shape[1]
    fn = feature_names[:n] if len(feature_names) >= n else feature_names + [f'F{i}' for i in range(len(feature_names), n)]

    errors    = get_reconstruction_errors(ae_model, batch_scaled)
    ae_preds  = ae_predict(errors, threshold)
    clf_preds = clf_predict(clf_model, batch_scaled)
    mode      = config.get('mode', 'union')
    hybrid_preds = np.maximum(ae_preds, clf_preds) if mode == 'union' \
                   else np.minimum(ae_preds, clf_preds)

    flagged_idx  = np.where(hybrid_preds == 1)[0]
    explanations = {}
    if len(flagged_idx) > 0:
        exps = explain_batch(explainer, batch_scaled[flagged_idx],
                             feature_names=fn, top_n=3)
        for i, idx in enumerate(flagged_idx):
            explanations[idx] = exps[i]

    rows = []
    for i in range(len(batch_raw)):
        rows.append({
            'Status':      '🔴 ATTACK' if hybrid_preds[i] else '🟢 Normal',
            'Autoencoder': '⚠️ Attack' if ae_preds[i]   else '✅ Normal',
            'XGBoost':     '⚠️ Attack' if clf_preds[i]  else '✅ Normal',
            'Recon Error': round(float(errors[i]), 6),
            'Top Reason':  explanations[i][0]['feature'] if i in explanations else '—',
        })
    return pd.DataFrame(rows), hybrid_preds, errors


# ─────────────────────────────────────────────
# SIMULATED TRAFFIC
# ─────────────────────────────────────────────
def simulate_traffic(n_samples, n_features, attack_prob=0.4):
    samples = np.random.rand(n_samples, n_features)
    for i in range(n_samples):
        if np.random.rand() < attack_prob:
            samples[i] += np.random.rand(n_features) * 2
    return samples


# ─────────────────────────────────────────────
# LIVE CAPTURE HELPERS
# ─────────────────────────────────────────────
@st.cache_resource
def get_capture_tools():
    """Try importing scapy-based capture modules."""
    try:
        from capture import list_interfaces, get_default_interface, capture_flows, check_sniffing_capability
        from feature_extractor import extract_features, align_to_model
        ifaces = list_interfaces()
        return capture_flows, extract_features, align_to_model, ifaces, check_sniffing_capability, None
    except ImportError as e:
        return None, None, None, [], None, str(e)
    except Exception as e:
        return None, None, None, [], None, str(e)


@st.cache_resource
def get_live_state():
    return {
        'lock': threading.Lock(),
        'buffer': [],
        'active': [False],
        'packet_count': [0]
    }


def _run_capture_thread(interface, duration, scaler, ae_model, threshold,
                        clf_model, explainer, config, feature_names,
                        capture_flows_fn, extract_features_fn, align_fn, state):
    """Background thread: capture → feature extract → detect → buffer result."""
    
    def packet_count_callback(count):
        state['packet_count'][0] = count

    def on_flow(key, pkts):
        log_path = "c:\\network-anomaly-detection\\capture_debug.log"
        with open(log_path, "a") as f:
            f.write(f"[{time.ctime()}] on_flow called for {key} with {len(pkts)} packets\n")
        try:
            feat = extract_features_fn(key, pkts)
            if not feat:
                with open("capture_debug.log", "a") as f:
                    f.write(f"[{time.ctime()}]   [WARN] Feature extraction returned None/empty for {key}\n")
                return
            X = align_fn(feat, 'models/feature_columns.pkl')
            df_row, hp, errs = process(X, ae_model, threshold,
                                       clf_model, explainer, scaler, config, feature_names)
            src, dst, sp, dp, proto = key
            proto_name = {6: 'TCP', 17: 'UDP', 1: 'ICMP'}.get(proto, str(proto))
            df_row.insert(0, 'Flow', f"{src}:{sp}→{dst}:{dp} [{proto_name}]")
            df_row.insert(1, 'Pkts', len(pkts))
            with state['lock']:
                state['buffer'].append(df_row)
                with open("capture_debug.log", "a") as f:
                    f.write(f"[{time.ctime()}]   [SUCCESS] Flow appended to buffer. Buffer size: {len(state['buffer'])}\n")
        except Exception as e:
            with open("capture_debug.log", "a") as f:
                f.write(f"[{time.ctime()}]   [ERROR] Processing flow {key}: {e}\n")
            print(f"  [ERROR] Processing flow {key}: {e}")

    try:
        capture_flows_fn(interface=interface, duration=duration,
                         flow_timeout=5.0, max_packets_per_flow=100,
                         on_flow_ready=on_flow, 
                         packet_count_callback=packet_count_callback,
                         verbose=True)
    except Exception as e:
        print(f"  [CRITICAL ERROR] Capture thread failed: {e}")
        # We can't use st.error here as we're in a thread, but we can set a flag
        # that the main loop will pick up.
        state['buffer'].append(f"ERROR: {e}")
    finally:
        state['active'][0] = False


# ─────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────
def _init_state():
    defaults = {
        'total_packets': 0,
        'total_attacks': 0,
        'history':       [],
        'live_thread':   None,
        'capture_error': None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ─────────────────────────────────────────────
# MAIN DASHBOARD
# ─────────────────────────────────────────────
def main():
    st.title("🛡️ Real-Time Network Anomaly Detection")
    st.markdown("**Hybrid ML** — Autoencoder + XGBoost + SHAP | Simulated & Live Capture modes")
    st.divider()

    # Load models
    try:
        ae_model, threshold, clf_model, explainer, scaler, config, feature_names = load_models()
        st.success("✅ All models loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        st.stop()

    n_features = scaler.n_features_in_
    _init_state()
    live_state = get_live_state()

    # ── Sidebar ──────────────────────────────
    st.sidebar.title("⚙️ Controls")
    detection_mode = st.sidebar.radio(
        "Detection Mode",
        ["🎲 Simulated Traffic", "📡 Live Capture"],
        index=0
    )
    st.sidebar.divider()

    # ── Simulated controls ──
    if detection_mode == "🎲 Simulated Traffic":
        n_packets    = st.sidebar.slider("Packets per batch", 5, 50, 10)
        attack_prob  = st.sidebar.slider("Attack probability", 0.0, 1.0, 0.4)
        auto_refresh = st.sidebar.toggle("Auto refresh (live mode)", value=False)
        refresh_rate = st.sidebar.slider("Refresh rate (sec)", 1, 10, 3)

    # ── Live capture controls ──
    else:
        capture_flows_fn, extract_fn, align_fn, ifaces, check_fn, cap_err = get_capture_tools()

        if cap_err:
            st.sidebar.error(f"⚠️ Scapy unavailable:\n{cap_err}")
            st.sidebar.info("Install: `pip install scapy`\nWindows: also install Npcap from https://npcap.com")
            capture_available = False
        else:
            capture_available = True

        if capture_available and ifaces:
            try:
                from scapy.arch.windows import get_windows_if_list
                friendly_map = {}
                for i in get_windows_if_list():
                    if 'guid' in i and 'name' in i:
                        friendly_map[f"\\Device\\NPF_{i['guid']}"] = i['name']
                
                # Special cases not in the list adapter
                friendly_map["\\Device\\NPF_Loopback"] = "Loopback (Npcap)"
            except:
                friendly_map = {}

            def format_iface(x):
                fname = friendly_map.get(x)
                return f"{fname} ({x})" if fname else x

            selected_iface = st.sidebar.selectbox(
                "Network Interface", 
                ifaces,
                format_func=format_iface
            )
            
            # --- Diagnostic Table ---
            with st.sidebar.expander("🔍 Interface Details"):
                try:
                    import psutil, socket
                    addrs = psutil.net_if_addrs()
                    stats = psutil.net_if_stats()
                    diag_rows = []
                    for name, snic in addrs.items():
                        is_up = stats[name].isup if name in stats else False
                        ip = next((a.address for a in snic if a.family == socket.AF_INET), "N/A")
                        diag_rows.append({"Name": name, "Status": "UP" if is_up else "DOWN", "IP": ip})
                    st.table(pd.DataFrame(diag_rows))
                except:
                    st.write("Diagnostic unavailable.")
        else:
            selected_iface = None
            if capture_available:
                st.sidebar.warning("No interfaces detected. Run as Administrator.")

        capture_dur = st.sidebar.slider("Capture duration (sec)", 10, 300, 60)

    st.sidebar.divider()
    st.sidebar.markdown("**Model Info**")
    st.sidebar.markdown(f"- Features: `{n_features}`")
    st.sidebar.markdown(f"- AE Threshold: `{threshold:.6f}`")
    st.sidebar.markdown(f"- Hybrid mode: `{config.get('mode', 'union')}`")

    # ── Metric cards ──────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    m1 = col1.empty()
    m2 = col2.empty()
    m3 = col3.empty()
    m4 = col4.empty()

    # ── Content areas ─────────────────────────
    if detection_mode == "🎲 Simulated Traffic":
        st.subheader("📡 Latest Packet Batch")
    else:
        st.subheader("📡 Captured Network Flows")

    table_area = st.empty()
    st.subheader("📈 Attack Rate Over Time")
    chart_area = st.empty()

    # ── Update metrics helper ──
    def update_metrics(df, errors):
        n_attacks = int((df['Status'] == '🔴 ATTACK').sum())
        n_total   = len(df)
        st.session_state.total_packets += n_total
        st.session_state.total_attacks += n_attacks
        ar = st.session_state.total_attacks / max(st.session_state.total_packets, 1) * 100
        st.session_state.history.append(round(ar, 1))
        if len(st.session_state.history) > 50:
            st.session_state.history.pop(0)
        m1.metric("Total Monitored", st.session_state.total_packets)
        m2.metric("Total Attacks",   st.session_state.total_attacks)
        m3.metric("Attack Rate",     f"{ar:.1f}%")
        m4.metric("Avg Recon Error", f"{errors.mean():.5f}")
        table_area.dataframe(df, use_container_width=True)
        hdf = pd.DataFrame({
            'Batch': range(len(st.session_state.history)),
            'Attack Rate (%)': st.session_state.history
        })
        chart_area.line_chart(hdf.set_index('Batch'))

    # ══════════════════════════════════════════
    # SIMULATED MODE
    # ══════════════════════════════════════════
    if detection_mode == "🎲 Simulated Traffic":
        def run_simulated():
            batch_raw = simulate_traffic(n_packets, n_features, attack_prob)
            df, hp, errs = process(batch_raw, ae_model, threshold,
                                   clf_model, explainer, scaler, config, feature_names)
            update_metrics(df, errs)

        if st.button("▶️ Run Detection Now", type="primary"):
            run_simulated()

        if auto_refresh:
            while True:
                run_simulated()
                time.sleep(refresh_rate)
                st.rerun()

    # ══════════════════════════════════════════
    # LIVE CAPTURE MODE
    # ══════════════════════════════════════════
    else:
        col_a, col_b = st.columns(2)

        with col_a:
            start_btn = st.button("▶️ Start Live Capture", type="primary",
                                  disabled=(not capture_available or not selected_iface
                                            or live_state['active'][0]))
        with col_b:
            stop_btn  = st.button("⏹ Stop Capture",
                                  disabled=not live_state['active'][0])

        if capture_available and not os.path.exists('models/feature_columns.pkl'):
            st.warning("⚠️ `models/feature_columns.pkl` not found. "
                       "Re-run `preprocess.py` and `train.py` to generate it before live capture.")

        if start_btn and selected_iface and capture_available:
            # RUN DIAGNOSTIC FIRST
            with st.spinner("Checking capture capabilities..."):
                ok, diag_msg = check_fn(selected_iface)
            
            if not ok:
                st.session_state.capture_error = diag_msg
                st.error(f"❌ {diag_msg}")
                if "Administrator" in diag_msg:
                    st.info("💡 Try running: `Start-Process powershell -Verb RunAs` and then run the dashboard again.")
                if "Npcap" in diag_msg:
                    st.info("💡 Download Npcap from: https://npcap.com (Check 'Install Npcap in WinPcap API-compatible Mode')")
            else:
                st.session_state.capture_error = None
                live_state['active'][0] = True
                live_state['buffer'].clear()
                live_state['packet_count'][0] = 0
                t = threading.Thread(
                    target=_run_capture_thread,
                    kwargs=dict(
                        interface=selected_iface,
                        duration=capture_dur,
                        scaler=scaler,
                        ae_model=ae_model,
                        threshold=threshold,
                        clf_model=clf_model,
                        explainer=explainer,
                        config=config,
                        feature_names=feature_names,
                        capture_flows_fn=capture_flows_fn,
                        extract_features_fn=extract_fn,
                        align_fn=align_fn,
                        state=live_state
                    ),
                    daemon=True
                )
                st.session_state.live_thread = t
                t.start()
                st.info(f"🟡 Capturing on `{selected_iface}` for {capture_dur}s …")

        if live_state['active'][0]:
            st.sidebar.metric("Packets Seen", live_state['packet_count'][0])
            if live_state['packet_count'][0] == 0:
                st.sidebar.warning("No traffic detected yet.")
            else:
                st.sidebar.success(f"Capturing... ({live_state['packet_count'][0]} packets)")

        if stop_btn:
            live_state['active'][0] = False
            st.warning("Capture stopped.")

        if live_state['active'][0] or live_state['buffer']:
            with live_state['lock']:
                if live_state['buffer']:
                    # Check for errors passed from thread
                    if isinstance(live_state['buffer'][-1], str) and live_state['buffer'][-1].startswith("ERROR:"):
                        st.session_state.capture_error = live_state['buffer'].pop()
                        live_state['active'][0] = False

                    if live_state['buffer']:
                        # Filter out any non-dataframe items (just in case)
                        dfs = [item for item in live_state['buffer'] if isinstance(item, pd.DataFrame)]
                        if dfs:
                            all_df = pd.concat(dfs, ignore_index=True)
                            err_col = all_df['Recon Error'] if 'Recon Error' in all_df.columns else pd.Series([0.0])
                            update_metrics(all_df.tail(50), err_col.values)
            
            if st.session_state.capture_error:
                st.error(f"❌ {st.session_state.capture_error}")

            if live_state['active'][0]:
                time.sleep(2)
                st.rerun()


if __name__ == '__main__':
    main()