import scapy.all as scapy
import time

def find_active_iface():
    ifaces = scapy.get_if_list()
    print(f"Scanning {len(ifaces)} interfaces for traffic (2 seconds each)...")
    
    active = []
    for iface in ifaces:
        print(f" Checking {iface}...", end=" ", flush=True)
        try:
            pkts = scapy.sniff(count=1, timeout=2.0, iface=iface, store=True)
            if pkts:
                print(f"FOUND {len(pkts)} packets!")
                active.append(iface)
            else:
                print("No packets.")
        except Exception as e:
            print(f"Error: {e}")
            
    if not active:
        print("\n[ALERT] No packets seen on ANY interface. Please browse a website or generate traffic during the scan!")
    else:
        print(f"\n[SUCCESS] Highly active interfaces: {active}")
        print("Please ensure you pick one of these in the Dashboard.")

if __name__ == '__main__':
    find_active_iface()
