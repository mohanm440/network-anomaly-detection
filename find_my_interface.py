import scapy.all as scapy
import psutil
import socket

print("--- System Interface Mapping ---")
addrs = psutil.net_if_addrs()
stats = psutil.net_if_stats()

# Get scapy interfaces
scapy_ifaces = scapy.get_if_list()

print(f"{'Name':<30} | {'Status':<10} | {'IP Address':<15}")
print("-" * 65)

active_iface_name = None

for name, snicaddrs in addrs.items():
    is_up = stats[name].isup if name in stats else False
    status = "UP" if is_up else "DOWN"
    
    ip = "N/A"
    for addr in snicaddrs:
        if addr.family == socket.AF_INET:
            ip = addr.address
            break
    
    print(f"{name:<30} | {status:<10} | {ip:<15}")
    
    # If it's UP and has a non-loopback IP, it's a strong candidate
    if is_up and ip != "N/A" and not ip.startswith("127."):
        active_iface_name = name

print("\n--- Scapy Interface List ---")
for i, sif in enumerate(scapy_ifaces):
    print(f"[{i}] {sif}")

if active_iface_name:
    print(f"\nYour active System Interface is likely: {active_iface_name}")
    print("Try to find a matching Guid or name in the Scapy list above.")
