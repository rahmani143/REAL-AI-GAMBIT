#!/usr/bin/env python3
"""
LeRobot Arm Port Checker for Linux
-----------------------------------
Detects USB serial ports used by SO-100 / SO-101 / LeRobot arms (Feetech / Dynamixel / ST-Link / CH340 / CP210x / FTDI).

Features:
- Lists all active USB serial devices (/dev/ttyACM*, /dev/ttyUSB*, /dev/serial/by-id/*).
- Filters out non-USB virtual serial ports (/dev/ttyS*).
- Checks Linux permissions (read/write access and dialout group).
- Interactive plug-and-detect mode (identifies the arm by plugging/unplugging).
- Live watch mode (--watch): monitors for newly connected robot USB cables.
- Optional servo ping test (--ping): tests Feetech motor communication on the detected port.
"""

import argparse
import glob
import os
import sys
import time
from pathlib import Path


def is_usb_port(device: str, hwid: str = "") -> bool:
    """Filter out motherboard / system UART ports (like ttyS0-ttyS31)."""
    dev_name = os.path.basename(device)
    if dev_name.startswith("ttyS") and not dev_name.startswith("ttyS0"):  # standard PC serial
        return False
    if dev_name.startswith("ttyACM") or dev_name.startswith("ttyUSB"):
        return True
    if "USB" in hwid.upper() or "VID:PID" in hwid.upper():
        return True
    return False


def get_by_id_map():
    """Map real device path (e.g. /dev/ttyACM0) to persistent /dev/serial/by-id/ symlink."""
    by_id_map = {}
    by_id_dir = Path("/dev/serial/by-id")
    if by_id_dir.exists():
        for link in by_id_dir.iterdir():
            try:
                target = str(link.resolve())
                by_id_map[target] = str(link)
            except Exception:
                pass
    return by_id_map


def scan_ports():
    """Scan all relevant USB serial ports and return detailed info."""
    try:
        import serial.tools.list_ports as list_ports
        all_ports = list_ports.comports()
    except ImportError:
        # Fallback to direct glob if pyserial is missing
        all_ports = []
        for path in sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")):
            class PortDummy:
                device = path
                description = "USB Serial Device"
                hwid = "n/a"
                manufacturer = "Unknown"
                vid = None
                pid = None
                serial_number = None
            all_ports.append(PortDummy())

    by_id_map = get_by_id_map()
    usb_ports = []

    for p in all_ports:
        device = p.device
        hwid = getattr(p, "hwid", "") or ""
        
        # Keep only USB serial ports
        if not is_usb_port(device, hwid) and device.startswith("/dev/ttyS"):
            continue

        # Check permissions
        can_read = os.access(device, os.R_OK)
        can_write = os.access(device, os.W_OK)
        
        usb_ports.append({
            "device": device,
            "by_id": by_id_map.get(device, None),
            "description": getattr(p, "description", "n/a"),
            "hwid": hwid,
            "manufacturer": getattr(p, "manufacturer", None),
            "vid": getattr(p, "vid", None),
            "pid": getattr(p, "pid", None),
            "serial_number": getattr(p, "serial_number", None),
            "readable": can_read,
            "writable": can_write,
        })

    return usb_ports


def print_ports_report(ports):
    """Format and print detected ports."""
    print("=" * 65)
    print(" 🤖 LeRobot Arm - USB Port Scanner (Linux)")
    print("=" * 65)

    if not ports:
        print("\n❌ No USB serial ports detected (/dev/ttyACM* or /dev/ttyUSB*).")
        print("\nTroubleshooting:")
        print("  1. Is the robot arm's USB cable plugged in securely?")
        print("  2. Is the arm's power switch ON?")
        print("  3. Run `lsusb` to check if your computer detects the USB chip.")
        print("  4. You can also run: python3 so101/check_port.py --watch")
        print("     and then plug in the USB cable to see it appear in real time.")
        print("=" * 65)
        return

    print(f"\nFound {len(ports)} USB serial device(s):\n")

    for i, p in enumerate(ports, start=1):
        dev = p["device"]
        by_id = p["by_id"]
        rw_ok = p["readable"] and p["writable"]
        perm_str = "✅ R/W OK" if rw_ok else "❌ PERMISSION DENIED"

        print(f"[{i}] Port: {dev}  ({perm_str})")
        if by_id:
            print(f"    By-ID link:   {by_id}")
        if p["description"] and p["description"] != "n/a":
            print(f"    Description:  {p['description']}")
        if p["manufacturer"]:
            print(f"    Manufacturer: {p['manufacturer']}")
        if p["vid"] and p["pid"]:
            print(f"    USB VID:PID:  {p['vid']:04X}:{p['pid']:04X}")
        if p["serial_number"]:
            print(f"    Serial Num:   {p['serial_number']}")

        if not rw_ok:
            print("\n    ⚠️  Permission issue detected! Fix it with:")
            print(f"        sudo usermod -aG dialout $USER")
            print(f"        sudo chmod 666 {dev}")
            print("        (You may need to log out and log back in for dialout group).")

        print("-" * 65)

    # Suggest commands
    best_port = ports[0]["device"]
    print("\n💡 Suggested command to test or run draw_circle.py:")
    print(f"   python3 so101/draw_circle.py --port {best_port} --urdf so101/so101_leader_new_calib.urdf\n")
    print("   Or if using persistent symlink (avoids port renumbering):")
    if ports[0]["by_id"]:
        print(f"   python3 so101/draw_circle.py --port {ports[0]['by_id']} --urdf so101/so101_leader_new_calib.urdf\n")


def interactive_detect():
    """Identify the arm by prompting the user to unplug and re-plug."""
    print("=" * 65)
    print(" 🔌 Interactive Port Detection (Plug / Unplug)")
    print("=" * 65)
    print("Step 1: If your arm USB cable is currently PLUGGED IN:")
    print("        Unplug the USB cable from your computer, then press Enter.")
    input("Press Enter when unplugged > ")

    time.sleep(0.5)
    before = {p["device"] for p in scan_ports()}

    print("\nStep 2: Now PLUG the robot arm USB cable back in.")
    input("Press Enter when plugged in > ")

    print("\nDetecting new port...")
    # Poll for up to 3 seconds for the OS to enumerate
    new_device = None
    for _ in range(6):
        time.sleep(0.5)
        after = {p["device"] for p in scan_ports()}
        diff = list(after - before)
        if diff:
            new_device = diff[0]
            break

    if new_device:
        print(f"\n🎉 Success! Robot arm detected on: {new_device}")
        by_id_map = get_by_id_map()
        if new_device in by_id_map:
            print(f"   Persistent By-ID: {by_id_map[new_device]}")
        print("\nNext step:")
        print(f"python3 so101/draw_circle.py --port {new_device} --urdf so101/so101_leader_new_calib.urdf\n")
    else:
        print("\n❌ No new port was detected.")
        print("Please check cable connection, power switch, or run with --watch.")


def watch_mode():
    """Continuously monitor and print whenever a USB serial device is plugged or unplugged."""
    print("=" * 65)
    print(" 👁️  Live Port Watcher (Plug or unplug your robot arm now)")
    print(" Press Ctrl+C to stop.")
    print("=" * 65)

    known_ports = {p["device"]: p for p in scan_ports()}
    if known_ports:
        print("Currently connected ports:")
        for dev in known_ports:
            print(f"  • {dev}")
    else:
        print("Waiting for USB device to be connected...")

    try:
        while True:
            time.sleep(0.5)
            current = {p["device"]: p for p in scan_ports()}
            added = set(current.keys()) - set(known_ports.keys())
            removed = set(known_ports.keys()) - set(current.keys())

            for dev in added:
                p = current[dev]
                desc = p.get("description") or "USB Device"
                print(f"\n[+] CONNECTED: {dev} ({desc})")
                by_id = p.get("by_id")
                if by_id:
                    print(f"    By-ID: {by_id}")
                print(f"    Run: python3 so101/draw_circle.py --port {dev} --urdf so101/so101_leader_new_calib.urdf")

            for dev in removed:
                print(f"\n[-] DISCONNECTED: {dev}")

            known_ports = current
    except KeyboardInterrupt:
        print("\nWatcher stopped.")


def ping_servos(port: str, baudrate: int = 1000000):
    """Optional Feetech bus test to check if servos respond on the port."""
    print(f"\nTesting Feetech bus on port {port} at {baudrate} baud...")
    try:
        from lerobot.motors.feetech.feetech import FeetechMotorsBus
        bus = FeetechMotorsBus(port=port, baudrate=baudrate)
        bus.connect()
        print("Connected to bus. Pinging motor IDs (1 to 6)...")
        found = []
        for mid in range(1, 7):
            try:
                # Attempt to ping
                if hasattr(bus, "ping") and bus.ping(mid):
                    found.append(mid)
            except Exception:
                pass
        bus.disconnect()
        if found:
            print(f"✅ Found responding motor IDs: {found}")
        else:
            print("Connected to serial port, but no response from motor IDs 1-6.")
            print("(Ensure 12V/motor power supply is turned on, not just USB power).")
    except Exception as e:
        print(f"Note: Feetech test could not complete ({e}).")


def main():
    parser = argparse.ArgumentParser(description="Check USB serial port for LeRobot / SO-101 arm.")
    parser.add_argument("-d", "--detect", action="store_true", help="Interactive plug/unplug detection")
    parser.add_argument("-w", "--watch", action="store_true", help="Live watch mode (detects when arm is plugged in)")
    parser.add_argument("-p", "--ping", action="store_true", help="Test Feetech servo ping on detected port")
    parser.add_argument("--baud", type=int, default=1000000, help="Baudrate for ping test (default: 1000000)")
    args = parser.parse_args()

    if args.watch:
        watch_mode()
        return

    if args.detect:
        interactive_detect()
        return

    ports = scan_ports()
    print_ports_report(ports)

    if ports and args.ping:
        ping_servos(ports[0]["device"], baudrate=args.baud)
    elif not ports:
        print("Tip: Run with `-d` for interactive plug/unplug guide, or `-w` to watch live:")
        print("   python3 so101/check_port.py --watch\n")


if __name__ == "__main__":
    main()
