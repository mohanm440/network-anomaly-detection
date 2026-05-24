import sys
import os
try:
    from scapy.all import sniff, get_if_list, conf
    print(f"Scapy version: {conf.version}")
    print("Interfaces found:")
    ifaces = get_if_list()
    for iface in ifaces:
        print(f"  - {iface}")
    
    if not ifaces:
        print("CRITICAL: No interfaces found.")
    else:
        test_iface = ifaces[0]
        print(f"\nAttempting to sniff 1 packet on {test_iface}...")
        try:
            sniff(count=1, timeout=5, iface=test_iface, store=False)
            print("SUCCESS: Sniffed 1 packet.")
        except Exception as e:
            print(f"FAILURE: Sniffing failed: {e}")
            
except ImportError:
    print("FAILURE: Scapy not installed.")
except Exception as e:
    print(f"FAILURE: Unexpected error: {e}")
