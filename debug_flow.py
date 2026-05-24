import sys
from scapy.all import sniff, IP
import time

def add_packet(pkt):
    print(f"[{time.ctime()}] pkt summary: {pkt.summary()}")
    if pkt.haslayer(IP):
        print("  -> Has IP layer.")
    else:
        print("  -> No IP layer!")
        try:
            print("  --> Layers:", pkt.layers())
        except Exception as e:
            print(f"Error getting layers: {e}")

if __name__ == '__main__':
    print("Sniffing 5 packets...")
    sniff(prn=add_packet, count=5, timeout=10)
