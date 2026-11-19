"""Receive Sensor Logger "HTTP Push" data on the laptop and show what arrives.

Usage: python sensorlogger_receiver.py [port]      (default port 8000)
In Sensor Logger on the iPhone set the push URL to http://<laptop IP>:<port>/data
Prints, once per second, every sensor name received with its sample rate and latest values,
so we can see whether the Apple Watch sensors are streamed live.
"""
import json
import socket
import sys
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
counts = defaultdict(int)
latest = {}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            msg = json.loads(body)
            for item in msg.get("payload", []):
                name = item.get("name", "?")
                counts[name] += 1
                latest[name] = item.get("values")
        except ValueError:
            print("Received non-JSON data:", body[:200])
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):  # keep the console quiet
        pass


def laptop_ips():
    try:
        return sorted({a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)})
    except OSError:
        return []


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    import threading
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("Listening. Push URL to enter in Sensor Logger (use the address on the phone's network):")
    for ip in laptop_ips():
        print(f"   http://{ip}:{PORT}/data")
    print("Waiting for data... Ctrl+C to stop.\n")
    try:
        while True:
            time.sleep(1)
            if counts:
                print(time.strftime("%H:%M:%S"))
                for name in sorted(counts):
                    vals = latest[name]
                    short = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in vals.items()} \
                        if isinstance(vals, dict) else vals
                    print(f"   {name:<28} {counts[name]:>4} samples/s   {short}")
                counts.clear()
    except KeyboardInterrupt:
        server.shutdown()
