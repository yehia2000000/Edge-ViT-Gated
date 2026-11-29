import sys
src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as fi, open(dst, "wb") as fo:
    hdr = fi.readline().decode("ascii", "replace").split()
    if not hdr or hdr[0] != "YUV4MPEG2":
        raise SystemExit("not a Y4M file")
    p = {x[0]: x[1:] for x in hdr[1:]}
    w, h = int(p["W"]), int(p["H"])
    size, n = w * h * 3 // 2, 0
    while True:
        tag = fi.readline()
        if not tag.startswith(b"FRAME"):
            break
        data = fi.read(size)
        if len(data) < size:
            break
        fo.write(data); n += 1
print(f"{n} frames {w}x{h} -> {dst}")