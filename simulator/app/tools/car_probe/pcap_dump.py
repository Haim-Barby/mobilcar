"""Minimal stdlib pcap reader: prints every IPv4 TCP/UDP packet (time, flow, len, payload hex)."""
import struct, sys
from collections import Counter

data = open(sys.argv[1], "rb").read()
magic = data[:4]
le = magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1")
nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
E = "<" if le else ">"
_, _, _, _, _, snap, link = struct.unpack(E + "IHHiIII", data[:24])
print("linktype", link, "nano", nano)
off, t0, rows = 24, None, []
while off + 16 <= len(data):
    ts, tu, incl, orig = struct.unpack(E + "IIII", data[off:off + 16])
    pkt = data[off + 16: off + 16 + incl]
    off += 16 + incl
    t = ts + tu / (1e9 if nano else 1e6)
    t0 = t if t0 is None else t0
    if link == 1:
        if struct.unpack(">H", pkt[12:14])[0] != 0x0800: continue
        pkt = pkt[14:]
    elif link == 113:
        pkt = pkt[16:]
    if not pkt or pkt[0] >> 4 != 4: continue
    ihl = (pkt[0] & 15) * 4
    proto = pkt[9]
    src = ".".join(map(str, pkt[12:16])); dst = ".".join(map(str, pkt[16:20]))
    l4 = pkt[ihl:]
    if proto == 17:
        sp, dp = struct.unpack(">HH", l4[:4]); pay = l4[8:]; P = "UDP"
    elif proto == 6:
        sp, dp = struct.unpack(">HH", l4[:4]); doff = (l4[12] >> 4) * 4; pay = l4[doff:]; P = "TCP"
    else:
        continue
    rows.append((t - t0, P, f"{src}:{sp}", f"{dst}:{dp}", pay))

flows = Counter((r[1], r[2], r[3]) for r in rows)
print("flows:")
for k, v in flows.most_common():
    print(" ", v, *k)
lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
for t, P, s, d, pay in rows[:lim]:
    txt = "".join(chr(b) if 32 <= b < 127 else "." for b in pay[:80])
    print(f"{t:8.3f} {P} {s:>22} -> {d:<22} {len(pay):5} {pay[:48].hex()}  {txt if P == 'TCP' else ''}")
