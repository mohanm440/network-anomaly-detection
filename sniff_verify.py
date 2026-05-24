from scapy.all import sniff, IP
import sys

def process_pkt(pkt):
    if pkt.haslayer(IP):
        print(f"  [PKT] {pkt[IP].src} -> {pkt[IP].dst} ({pkt.summary()})")

print("Starting 10-second packet sniff test...")
print("If you don't see any output, generate some web traffic (e.g. open a website).")

try:
    sniff(prn=process_pkt, timeout=10, store=False)
    print("\nSniff test complete.")
except Exception as e:
    print(f"\nERROR: {e}")
