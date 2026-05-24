import sys
from scapy.all import sniff, IP, IPv6
import time

def add_packet(pkt):
    print(f"[{time.ctime()}] pkt summary: {pkt.summary()}")
    if pkt.haslayer(IP):
        print("  -> Has IP layer.")
    elif pkt.haslayer(IPv6):
        print("  -> Has IPv6 layer.")
    else:
        print("  -> No IP/IPv6 layer!")
        try:
            print("  --> Layers:", pkt.layers())
        except Exception as e:
            print(f"Error getting layers: {e}")

if __name__ == '__main__':
    iface = r"\Device\NPF_{BBAA828E-7384-43BB-865D-6048B341A0E9}"
    print(f"Sniffing 5 packets on {iface}...")
    try:
        sniff(iface=iface, prn=add_packet, count=15, timeout=10)
    except Exception as e:
        print(f"Error sniffing on interface: {e}")
