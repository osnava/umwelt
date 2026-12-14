"""Enumerate DirectShow capture formats of a video input device (Windows).

Prints JSON: device name, current format, and every advertised
(fourcc, width, height, fps) capability via IAMStreamConfig — the Windows
half of a camera profile (see README.md). The Linux/Jetson half is
`v4l2-ctl -d /dev/videoN --list-formats-ext`.

Usage:  python enumerate_dshow.py [device_index]   (default 0; list printed on error)
Deps:   pip install pygrabber   (pulls comtypes)

Field notes:
- Each format usually appears twice: FORMAT_VideoInfo and FORMAT_VideoInfo2
  (aspect-ratio variant) — same mode, kept deduplicated by (fourcc,w,h,fps)
  in the `modes` array; `caps` keeps the raw per-index rows.
- bit_rate is the driver's nominal uncompressed-equivalent figure, not the
  actual MJPG wire rate.
"""
import ctypes
import json
import sys

from comtypes import GUID
from pygrabber.dshow_core import BITMAPINFOHEADER, IAMStreamConfig, VIDEOINFOHEADER
from pygrabber.dshow_graph import FilterGraph, FilterType
from pygrabber.win_common_types import REFERENCE_TIME
from ctypes.wintypes import DWORD, RECT

FMT_VIDEOINFO = "05589f80-c356-11ce-bf01-00aa0055595a"
FMT_VIDEOINFO2 = "f72a76a0-eb0a-11d0-ace4-0000c0cc16ba"


class VIDEOINFOHEADER2(ctypes.Structure):
    _fields_ = [
        ("rcSource", RECT), ("rcTarget", RECT),
        ("dwBitRate", DWORD), ("dwBitErrorRate", DWORD),
        ("avg_time_per_frame", REFERENCE_TIME),
        ("dwInterlaceFlags", DWORD), ("dwCopyProtectFlags", DWORD),
        ("dwPictAspectRatioX", DWORD), ("dwPictAspectRatioY", DWORD),
        ("dwControlFlags", DWORD),  # union with dwReserved1 — one DWORD
        ("dwReserved2", DWORD),
        ("bmi_header", BITMAPINFOHEADER),
    ]


def subtype_fourcc(g: GUID) -> str:
    """Decode {XXXXXXXX-0000-0010-8000-00AA00389B71} subtypes to their fourcc."""
    s = str(g).strip("{}").lower()
    if s[9:] == "0000-0010-8000-00aa00389b71":
        d = g.Data1
        raw = bytes([(d >> 0) & 0xFF, (d >> 8) & 0xFF, (d >> 16) & 0xFF, (d >> 24) & 0xFF])
        try:
            return raw.decode("ascii")
        except UnicodeDecodeError:
            return s
    return {"e436eb7c-524f-11ce-9f53-0020af0ba770": "RGB24",
            "e436eb7d-524f-11ce-9f53-0020af0ba770": "RGB32"}.get(s, s)


def unwrap(pmt):
    return pmt.contents if hasattr(pmt, "contents") and hasattr(pmt.contents, "subtype") else pmt


def parse(mt):
    f = str(mt.formattype).strip("{}").lower()
    if f == FMT_VIDEOINFO:
        v = ctypes.cast(mt.pbFormat, ctypes.POINTER(VIDEOINFOHEADER)).contents
        w, h, atpf, br = v.bmi_header.biWidth, v.bmi_header.biHeight, int(v.avg_time_per_frame), int(v.bit_rate)
    elif f == FMT_VIDEOINFO2:
        v = ctypes.cast(mt.pbFormat, ctypes.POINTER(VIDEOINFOHEADER2)).contents
        w, h, atpf, br = v.bmi_header.biWidth, v.bmi_header.biHeight, int(v.avg_time_per_frame), int(v.dwBitRate)
    else:
        return None
    return {"subtype": subtype_fourcc(mt.subtype), "formattype": f,
            "width": w, "height": abs(h), "fps": round(1e7 / atpf, 3) if atpf else None,
            "bit_rate": br}


def main(dev_index: int) -> int:
    g = FilterGraph()
    devices = g.get_input_devices()
    if not 0 <= dev_index < len(devices):
        print(json.dumps({"error": f"index {dev_index} out of range", "devices": devices}, indent=1))
        return 1
    g.add_video_input_device(dev_index)
    sc = g.filters[FilterType.video_input].get_out().QueryInterface(IAMStreamConfig)

    count, _ = sc.GetNumberOfCapabilities()
    caps, modes = [], []
    for i in range(count):
        pmt, _scc = sc.GetStreamCaps(i)
        row = parse(unwrap(pmt)) or {"index": i, "note": "unparsed formattype"}
        row["index"] = i
        caps.append(row)
        key = (row.get("subtype"), row.get("width"), row.get("height"), row.get("fps"))
        if "width" in row and key not in [(m["subtype"], m["width"], m["height"], m["fps"]) for m in modes]:
            modes.append({k: row[k] for k in ("subtype", "width", "height", "fps")})

    cur = parse(unwrap(sc.GetFormat()[0]))

    print(json.dumps({"device": devices[dev_index], "current_format": cur,
                      "n_caps": count, "modes": modes, "caps": caps}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
