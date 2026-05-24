"""
capture.py — Live network packet capture using scapy.

Sniffs packets on a network interface, groups them into flows
(by 5-tuple), and yields completed flows for feature extraction.

Requirements:
  pip install scapy
  Windows: also requires Npcap (https://npcap.com)
  Linux/macOS: run with sudo
"""

import time
import threading
from collections import defaultdict

try:
    from scapy.all import sniff, IP, IPv6, TCP, UDP, ICMP
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False

# ─────────────────────────────────────────────
# FLOW KEY HELPER
# ─────────────────────────────────────────────
def _flow_key(pkt):
    """
    Build a canonical 5-tuple flow key from a scapy packet.
    Returns None if packet has no IP layer.
    """
    if pkt.haslayer(IP):
        src_ip  = pkt[IP].src
        dst_ip  = pkt[IP].dst
        proto   = pkt[IP].proto
    elif pkt.haslayer(IPv6):
        src_ip  = pkt[IPv6].src
        dst_ip  = pkt[IPv6].dst
        proto   = pkt[IPv6].nh
    else:
        return None

    src_port, dst_port = 0, 0
    if pkt.haslayer(TCP):
        src_port = pkt[TCP].sport
        dst_port = pkt[TCP].dport
    elif pkt.haslayer(UDP):
        src_port = pkt[UDP].sport
        dst_port = pkt[UDP].dport

    # Canonical: always put smaller address first for bidirectional grouping
    if (src_ip, src_port) > (dst_ip, dst_port):
        return (dst_ip, src_ip, dst_port, src_port, proto)
    return (src_ip, dst_ip, src_port, dst_port, proto)


# ─────────────────────────────────────────────
# FLOW COLLECTOR
# ─────────────────────────────────────────────
class FlowCollector:
    """
    Collects packets into flows by 5-tuple.
    A flow is considered 'complete' when:
      - It reaches max_packets packets, OR
      - No new packet arrives within flow_timeout seconds (idle expiry)
    """
    def __init__(self, flow_timeout=1.0, max_packets=50):
        self.flow_timeout  = flow_timeout
        self.max_packets   = max_packets
        self._flows        = defaultdict(list)    # key → [packets]
        self._last_seen    = {}                   # key → timestamp
        self._lock         = threading.Lock()
        self.completed     = []                   # finished flows ready for feature extraction
        self.total_packets_seen = 0               # diagnostic counter
        # Ensure log file is created in root
        self.log_path = "c:\\network-anomaly-detection\\capture_debug.log"

    def add_packet(self, pkt, packet_count_callback=None):
        key = _flow_key(pkt)
        self.total_packets_seen += 1
        
        if packet_count_callback:
            packet_count_callback(self.total_packets_seen)

        if key is None:
            return
        
        with open(self.log_path, "a") as f:
            f.write(f"[{time.ctime()}] Packet received for {key}\n")

        ts = time.time()
        with self._lock:
            self._flows[key].append(pkt)
            self._last_seen[key] = ts
            if len(self._flows[key]) >= self.max_packets:
                with open(self.log_path, "a") as f:
                    f.write(f"[{time.ctime()}]   [INFO] Finalizing flow {key} (hit max packets)\n")
                self._finalize(key)

    def _finalize(self, key):
        """Move a flow from active to completed (must hold lock)."""
        pkts = self._flows.pop(key)
        self._last_seen.pop(key, None)
        self.completed.append((key, pkts))

    def expire_idle_flows(self):
        """Call periodically to expire flows that have gone quiet."""
        now = time.time()
        with self._lock:
            expired = [k for k, ts in self._last_seen.items()
                       if now - ts > self.flow_timeout]
            for key in expired:
                self._finalize(key)

    def flush_all(self):
        """Force-complete all active flows (called at capture end)."""
        with self._lock:
            for key in list(self._flows.keys()):
                self._finalize(key)

    def pop_completed(self):
        """Return and clear the list of completed flows."""
        with self._lock:
            done = self.completed[:]
            self.completed.clear()
        return done


# ─────────────────────────────────────────────
# INTERFACE AUTO-DETECT
# ─────────────────────────────────────────────
def list_interfaces():
    """Return available network interfaces (requires scapy)."""
    if not SCAPY_AVAILABLE:
        return []
    try:
        from scapy.arch import get_if_list
        return get_if_list()
    except Exception:
        return []


def get_default_interface():
    """Pick the first non-loopback interface, or 'lo' as fallback."""
    ifaces = list_interfaces()
    for iface in ifaces:
        low = iface.lower()
        if 'loopback' not in low and low not in ('lo', '\\device\\npf_loopback'):
            return iface
    return ifaces[0] if ifaces else None


# ─────────────────────────────────────────────
# CAPTURE FUNCTION
# ─────────────────────────────────────────────
def capture_flows(interface=None, duration=30.0,
                  flow_timeout=5.0, max_packets_per_flow=100,
                  on_flow_ready=None, packet_count_callback=None,
                  verbose=True, bpf_filter="ip or ip6"):
    """
    Capture packets from `interface` for `duration` seconds.
    Yields completed flows via `on_flow_ready(key, packets)` callback.

    Parameters
    ----------
    interface        : str  — NIC name. None = auto-detect.
    duration         : float — total capture time in seconds.
    flow_timeout     : float — idle seconds before a flow is finalized.
    max_packets_per_flow : int — hard cap per flow.
    on_flow_ready    : callable(key, pkts) — called whenever a flow completes.
    verbose          : bool — print progress.
    """
    if not SCAPY_AVAILABLE:
        raise RuntimeError(
            "scapy is not installed. Run: pip install scapy\n"
            "On Windows also install Npcap from https://npcap.com"
        )

    if interface is None:
        interface = get_default_interface()
        if interface is None:
            raise RuntimeError("Could not detect a network interface. Please specify one.")
        if verbose:
            print(f"  Auto-detected interface: {interface}")

    collector = FlowCollector(
        flow_timeout=flow_timeout,
        max_packets=max_packets_per_flow
    )

    stop_event = threading.Event()

    def _expire_loop():
        while not stop_event.is_set():
            collector.expire_idle_flows()
            # Drain completed flows and call callback
            for key, pkts in collector.pop_completed():
                if on_flow_ready:
                    on_flow_ready(key, pkts)
            time.sleep(1.0)

    expiry_thread = threading.Thread(target=_expire_loop, daemon=True)
    expiry_thread.start()

    if verbose:
        print(f"  Capturing on [{interface}] for {duration}s …")

    try:
        sniff(
            iface=interface,
            prn=lambda p: collector.add_packet(p, packet_count_callback),
            timeout=duration,
            store=False,
            filter=bpf_filter          # configured traffic filter
        )
    finally:
        stop_event.set()
        expiry_thread.join(timeout=3)
        collector.flush_all()
        # Drain any remaining completed flows
        for key, pkts in collector.pop_completed():
            if on_flow_ready:
                on_flow_ready(key, pkts)

    if verbose:
        print("  Capture complete.")


def check_sniffing_capability(interface=None):
    """
    Check if scapy can actually sniff on this system.
    Returns (bool available, str error_message).
    """
    if not SCAPY_AVAILABLE:
        return False, "Scapy library not found."

    if interface is None:
        interface = get_default_interface()
    
    if interface is None:
        return False, "No network interface detected."

    try:
        # Try a tiny sniff (1 packet, 1 second)
        # If it fails due to permissions or missing Npcap, it throws here.
        sniff(count=1, timeout=1.0, iface=interface, store=False)
        return True, ""
    except Exception as e:
        msg = str(e)
        if "raw socket" in msg.lower():
            return False, "Access denied: Sniffing requires Administrator privileges."
        if "pcap" in msg.lower() or "npcap" in msg.lower():
            return False, "Npcap not found: Please install Npcap from https://npcap.com"
        return False, f"Sniffing error: {msg}"


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("Available interfaces:")
    for iface in list_interfaces():
        print(f"  {iface}")

    default = get_default_interface()
    print(f"\nDefault interface: {default}")

    flows_seen = []

    def on_flow(key, pkts):
        print(f"  Flow complete: {key[0]}:{key[2]} → {key[1]}:{key[3]}  ({len(pkts)} pkts)")
        flows_seen.append((key, pkts))

    print("\nCapturing for 10 seconds (generate some traffic to test)…")
    capture_flows(interface=default, duration=10, on_flow_ready=on_flow, verbose=True)
    print(f"\nTotal flows captured: {len(flows_seen)}")
