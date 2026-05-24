import psutil
import socket
import scapy.all as scapy

def list_ifaces():
    addrs = psutil.net_if_addrs()
    stats = psutil.net_if_stats()
    scapy_ifaces = scapy.get_if_list()

    print(f"{'Interface Name':<30} | {'Status':<10} | {'IP Address':<15}")
    print("-" * 65)

    for name, snicaddrs in addrs.items():
        is_up = stats[name].isup if name in stats else False
        status = "UP" if is_up else "DOWN"
        ip = "N/A"
        for addr in snicaddrs:
            if addr.family == socket.AF_INET:
                ip = addr.address
                break
        print(f"{name:<30} | {status:<10} | {ip:<15}")

    print("\n--- Scapy Interfaces (use these in Dashboard) ---")
    for iface in scapy_ifaces:
        print(f" - {iface}")

if __name__ == '__main__':
    list_ifaces()
