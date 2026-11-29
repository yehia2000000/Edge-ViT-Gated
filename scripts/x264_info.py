"""
x264_info.py - print the encoder settings stored inside H.264 files.

x264 writes its full option string into the bitstream (an SEI message). This script finds it
and prints the settings the paper needs: GOP length (keyint), B-frames, reference frames,
rate control (crf or qp) and profile hints.

  python scripts/x264_info.py C:\\path\\to\\JM\\bin\\*.264
  python scripts/x264_info.py hall.264 news.264
"""
import glob
import re
import sys

KEYS = ["keyint", "keyint_min", "bframes", "ref", "rc", "crf", "qp", "cabac", "8x8dct"]

files = [f for a in sys.argv[1:] for f in (glob.glob(a) or [a])]
if not files:
    sys.exit(__doc__)
for f in files:
    try:
        data = open(f, "rb").read()
    except OSError as e:
        print(f"{f}: cannot open ({e})")
        continue
    i = data.find(b"x264 - core")
    if i < 0:
        print(f"{f}: no x264 string (encoded with another encoder?)")
        continue
    end = data.find(b"\x00", i)
    s = data[i:end if end > 0 else i + 2000].decode("ascii", errors="ignore")
    opts = dict(re.findall(r"(\w+)=([^ ]+)", s))
    print(f"{f}:")
    print("   " + "  ".join(f"{k}={opts[k]}" for k in KEYS if k in opts))
