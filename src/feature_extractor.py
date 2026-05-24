"""
feature_extractor.py — Convert scapy flow packets into CIC-style feature vectors.

Produces a feature vector that closely mirrors the CICIDS2017 dataset columns,
including flow duration, packet/byte counts, IAT stats, and TCP flag counts.

The resulting DataFrame row is aligned to models/feature_columns.pkl so it
can be fed directly into the trained scaler and model.
"""

import numpy as np
import pandas as pd
import pickle
import os
import sys

try:
    from scapy.all import IP, IPv6, TCP, UDP, ICMP
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def _safe_stats(arr):
    """Return (mean, std, min, max) for a list; zeros if empty."""
    if not arr:
        return 0.0, 0.0, 0.0, 0.0
    a = np.array(arr, dtype=float)
    return float(a.mean()), float(a.std()), float(a.min()), float(a.max())


def _packet_len(pkt):
    """Total IP packet length in bytes."""
    if SCAPY_AVAILABLE:
        if pkt.haslayer(IP):
            return len(pkt[IP])
        elif pkt.haslayer(IPv6):
            return len(pkt[IPv6])
    return len(bytes(pkt))


def _is_fwd(pkt, fwd_ip, fwd_port):
    """True if packet travels in the forward direction."""
    if not SCAPY_AVAILABLE:
        return True
    
    if pkt.haslayer(IP):
        src_ip = pkt[IP].src
    elif pkt.haslayer(IPv6):
        src_ip = pkt[IPv6].src
    else:
        return True

    if src_ip != fwd_ip:
        return False
    sport = pkt.sport if hasattr(pkt, 'sport') else 0
    return sport == fwd_port


# ─────────────────────────────────────────────
# FLOW → FEATURE VECTOR
# ─────────────────────────────────────────────
def extract_features(key, packets):
    """
    Convert a list of scapy packets (one flow) into a feature dict.

    Parameters
    ----------
    key     : 5-tuple (src_ip, dst_ip, src_port, dst_port, proto)
    packets : list of scapy packets

    Returns
    -------
    dict mapping feature name → value
    """
    if not packets:
        return {}

    src_ip, dst_ip, src_port, dst_port, proto = key

    # Timestamps
    timestamps = [float(pkt.time) for pkt in packets]
    timestamps.sort()
    flow_duration = (timestamps[-1] - timestamps[0]) * 1e6  # microseconds

    # Split into forward / backward
    fwd_pkts = [p for p in packets if _is_fwd(p, src_ip, src_port)]
    bwd_pkts = [p for p in packets if not _is_fwd(p, src_ip, src_port)]

    fwd_lens = [_packet_len(p) for p in fwd_pkts]
    bwd_lens = [_packet_len(p) for p in bwd_pkts]
    all_lens = fwd_lens + bwd_lens

    # IAT (inter-arrival times)
    def iat(ts_list):
        ts = sorted(ts_list)
        return [ts[i+1] - ts[i] for i in range(len(ts)-1)] if len(ts) > 1 else []

    fwd_times = sorted([float(p.time) for p in fwd_pkts])
    bwd_times = sorted([float(p.time) for p in bwd_pkts])
    all_times  = sorted(timestamps)

    flow_iat   = iat(all_times)
    fwd_iat    = iat(fwd_times)
    bwd_iat    = iat(bwd_times)

    # TCP flags
    def count_flags(pkt_list):
        counts = {
            'FIN': 0, 'SYN': 0, 'RST': 0, 'PSH': 0,
            'ACK': 0, 'URG': 0, 'CWE': 0, 'ECE': 0
        }
        for p in pkt_list:
            if SCAPY_AVAILABLE and p.haslayer(TCP):
                flags = p[TCP].flags
                if flags & 0x01: counts['FIN'] += 1
                if flags & 0x02: counts['SYN'] += 1
                if flags & 0x04: counts['RST'] += 1
                if flags & 0x08: counts['PSH'] += 1
                if flags & 0x10: counts['ACK'] += 1
                if flags & 0x20: counts['URG'] += 1
                if flags & 0x40: counts['CWE'] += 1
                if flags & 0x80: counts['ECE'] += 1
        return counts

    all_flags = count_flags(packets)
    fwd_flags = count_flags(fwd_pkts)

    # Header lengths
    def header_len(pkt):
        if SCAPY_AVAILABLE and pkt.haslayer(TCP):
            return pkt[TCP].dataofs * 4
        elif SCAPY_AVAILABLE and pkt.haslayer(UDP):
            return 8
        return 0

    fwd_hdr = [header_len(p) for p in fwd_pkts]
    bwd_hdr = [header_len(p) for p in bwd_pkts]

    # Aggregate stats helpers
    fl_m, fl_s, fl_mn, fl_mx = _safe_stats(all_lens)
    fwd_m, fwd_s, fwd_mn, fwd_mx = _safe_stats(fwd_lens)
    bwd_m, bwd_s, bwd_mn, bwd_mx = _safe_stats(bwd_lens)
    fiat_m, fiat_s, fiat_mn, fiat_mx = _safe_stats(flow_iat)
    fwdiat_m, fwdiat_s, fwdiat_mn, fwdiat_mx = _safe_stats(fwd_iat)
    bwdiat_m, bwdiat_s, bwdiat_mn, bwdiat_mx = _safe_stats(bwd_iat)

    n_fwd = len(fwd_pkts)
    n_bwd = len(bwd_pkts)
    tot   = n_fwd + n_bwd

    # Bits per second
    dur_s = max(flow_duration / 1e6, 1e-9)
    flow_bytes_per_s  = sum(all_lens) / dur_s
    flow_pkts_per_s   = tot / dur_s
    fwd_pkts_per_s    = n_fwd / dur_s
    bwd_pkts_per_s    = n_bwd / dur_s

    # Ratio features
    down_up_ratio = n_bwd / max(n_fwd, 1)
    avg_pkt_size  = fl_m
    avg_fwd_seg   = fwd_m
    avg_bwd_seg   = bwd_m

    feat = {
        # Flow basics
        'Flow Duration':               flow_duration,
        'Total Fwd Packets':           n_fwd,
        'Total Backward Packets':      n_bwd,
        'Total Length of Fwd Packets': sum(fwd_lens),
        'Total Length of Bwd Packets': sum(bwd_lens),

        # Fwd packet length
        'Fwd Packet Length Max':  fwd_mx,
        'Fwd Packet Length Min':  fwd_mn,
        'Fwd Packet Length Mean': fwd_m,
        'Fwd Packet Length Std':  fwd_s,

        # Bwd packet length
        'Bwd Packet Length Max':  bwd_mx,
        'Bwd Packet Length Min':  bwd_mn,
        'Bwd Packet Length Mean': bwd_m,
        'Bwd Packet Length Std':  bwd_s,

        # Throughput
        'Flow Bytes/s':           flow_bytes_per_s,
        'Flow Packets/s':         flow_pkts_per_s,

        # Flow IAT
        'Flow IAT Mean': fiat_m,
        'Flow IAT Std':  fiat_s,
        'Flow IAT Max':  fiat_mx,
        'Flow IAT Min':  fiat_mn,

        # Fwd IAT
        'Fwd IAT Total': sum(fwd_iat) if fwd_iat else 0.0,
        'Fwd IAT Mean':  fwdiat_m,
        'Fwd IAT Std':   fwdiat_s,
        'Fwd IAT Max':   fwdiat_mx,
        'Fwd IAT Min':   fwdiat_mn,

        # Bwd IAT
        'Bwd IAT Total': sum(bwd_iat) if bwd_iat else 0.0,
        'Bwd IAT Mean':  bwdiat_m,
        'Bwd IAT Std':   bwdiat_s,
        'Bwd IAT Max':   bwdiat_mx,
        'Bwd IAT Min':   bwdiat_mn,

        # Flags (all packets)
        'Fwd PSH Flags': fwd_flags.get('PSH', 0),
        'Bwd PSH Flags': all_flags.get('PSH', 0) - fwd_flags.get('PSH', 0),
        'Fwd URG Flags': fwd_flags.get('URG', 0),
        'Bwd URG Flags': all_flags.get('URG', 0) - fwd_flags.get('URG', 0),
        'FIN Flag Count': all_flags.get('FIN', 0),
        'SYN Flag Count': all_flags.get('SYN', 0),
        'RST Flag Count': all_flags.get('RST', 0),
        'PSH Flag Count': all_flags.get('PSH', 0),
        'ACK Flag Count': all_flags.get('ACK', 0),
        'URG Flag Count': all_flags.get('URG', 0),
        'CWE Flag Count': all_flags.get('CWE', 0),
        'ECE Flag Count': all_flags.get('ECE', 0),

        # Header length
        'Fwd Header Length':   sum(fwd_hdr),
        'Bwd Header Length':   sum(bwd_hdr),
        'Fwd Header Length.1': sum(fwd_hdr),  # CICIDS2017 duplicate col

        # Ratios
        'Down/Up Ratio':       down_up_ratio,
        'Average Packet Size': avg_pkt_size,
        'Avg Fwd Segment Size': avg_fwd_seg,
        'Avg Bwd Segment Size': avg_bwd_seg,

        # Rate
        'Fwd Packets/s': fwd_pkts_per_s,
        'Bwd Packets/s': bwd_pkts_per_s,

        # Packet length (all)
        'Packet Length Min':    fl_mn,
        'Packet Length Max':    fl_mx,
        'Packet Length Mean':   fl_m,
        'Packet Length Std':    fl_s,
        'Packet Length Variance': fl_s ** 2,

        # Bulk (placeholder — real CICFlowMeter requires deeper inspection)
        'Fwd Avg Bytes/Bulk':   0.0,
        'Fwd Avg Packets/Bulk': 0.0,
        'Fwd Avg Bulk Rate':    0.0,
        'Bwd Avg Bytes/Bulk':   0.0,
        'Bwd Avg Packets/Bulk': 0.0,
        'Bwd Avg Bulk Rate':    0.0,

        # Subflow
        'Subflow Fwd Packets': n_fwd,
        'Subflow Fwd Bytes':   sum(fwd_lens),
        'Subflow Bwd Packets': n_bwd,
        'Subflow Bwd Bytes':   sum(bwd_lens),

        # Init window sizes (TCP)
        'Init_Win_bytes_forward':  (fwd_pkts[0][TCP].window
                                    if fwd_pkts and SCAPY_AVAILABLE and fwd_pkts[0].haslayer(TCP)
                                    else 0),
        'Init_Win_bytes_backward': (bwd_pkts[0][TCP].window
                                    if bwd_pkts and SCAPY_AVAILABLE and bwd_pkts[0].haslayer(TCP)
                                    else 0),

        # Active/idle (simplified — requires deeper flow splitting)
        'Active Mean': 0.0, 'Active Std': 0.0,
        'Active Max':  0.0, 'Active Min': 0.0,
        'Idle Mean':   0.0, 'Idle Std':   0.0,
        'Idle Max':    0.0, 'Idle Min':   0.0,

        # act_data_pkt_fwd
        'act_data_pkt_fwd': n_fwd,
        'min_seg_size_forward': fwd_mn,
    }

    return feat


# ─────────────────────────────────────────────
# ALIGN TO MODEL FEATURE COLUMNS
# ─────────────────────────────────────────────
def align_to_model(feat_dict, feature_columns_path='models/feature_columns.pkl'):
    """
    Given a raw feature dict, return a numpy array aligned to the columns
    the trained model expects. Missing features are filled with 0.
    """
    if not os.path.exists(feature_columns_path):
        raise FileNotFoundError(
            f"Feature columns file not found: {feature_columns_path}\n"
            "Run preprocess.py first to generate it."
        )
    with open(feature_columns_path, 'rb') as f:
        columns = pickle.load(f)

    row = [feat_dict.get(col, 0.0) for col in columns]
    return np.array(row, dtype=np.float32).reshape(1, -1)


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("Feature extractor self-test (no live capture needed)")

    # Simulate a dummy flow using scapy packets if available
    if SCAPY_AVAILABLE:
        from scapy.all import Ether
        dummy_pkts = [
            IP(src="192.168.1.1", dst="10.0.0.1") / TCP(sport=12345, dport=80, flags="S"),
            IP(src="10.0.0.1",   dst="192.168.1.1") / TCP(sport=80, dport=12345, flags="SA"),
            IP(src="192.168.1.1", dst="10.0.0.1") / TCP(sport=12345, dport=80, flags="A"),
        ]
        import time as _time
        for i, p in enumerate(dummy_pkts):
            p.time = _time.time() + i * 0.1

        key = ("192.168.1.1", "10.0.0.1", 12345, 80, 6)
        feat = extract_features(key, dummy_pkts)
        print(f"\nExtracted {len(feat)} features from dummy flow:")
        for k, v in list(feat.items())[:10]:
            print(f"  {k}: {v}")
        print("  ...")
    else:
        print("scapy not available — install with: pip install scapy")

    print("\nDone.")
