"""Inventory candidate training data. No forgery labels or test splits inferred."""
import hashlib
import json
from pathlib import Path
import struct
import zlib

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests

ROOT = Path("data/pilot")
PLATES = "zenitsu09/ccpd-subset-30k/resolve/d38adab29043bc5059446ef0f15b4b09e982d097/ccpd_subset_30k.zip"
FACES = "bitmind/face-swap/resolve/bef3ff0a292a73d3b6fdfe9d0f3acad2c454a8bd/data/face_train.parquet"


def fetch(name, source, digest, size):
    path = ROOT / name
    if not path.exists():
        url = source if source.startswith("https://") else "https://huggingface.co/datasets/" + source
        with requests.get(url, stream=True,
                          headers={"Range": f"bytes=0-{size-1}"}, timeout=120) as r:
            r.raise_for_status()
            data = r.raw.read(size)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Incomplete or changed download for {name}")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Corrupt cache for {name}")
    return path


def plate_images(data):
    # Only fetch a prefix of the 1.6 GB ZIP. Its central directory is at the end.
    pos = 0
    while pos + 30 <= len(data):
        sig, _, flags, method, _, _, crc, n, size, length, extra = struct.unpack_from(
            "<4s5H3I2H", data, pos)
        if sig != b"PK\x03\x04" or flags & 9 or method != 8 or size > 8_000_000:
            raise ValueError("Unexpected CCPD archive layout")
        pos += 30
        name = data[pos:pos+length].decode()
        pos += length + extra
        if pos + n > len(data):
            break
        image = zlib.decompress(data[pos:pos+n], -15)
        pos += n
        if len(image) != size or zlib.crc32(image) != crc:
            raise ValueError("Invalid JPEG archive member")
        yield name, image


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    plates = fetch("plates.part", PLATES,
                   "340b115a26571b23646c2096a5bbb7147eacd6cdc0dde1c368d2acab569cea22", 24000000)
    faces = fetch("face_train.parquet", FACES,
                  "df4b253bf5b02e699e6f225d8eae180cc896831f66ddb271c68c8dbaba464c8b", 70297837)
    model = fetch("yunet.onnx", "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
                  "main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                  "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", 232589)
    detector = cv2.FaceDetectorYN_create(str(model), "", (320, 320), 0.8)
    rows, seen, vehicles = [], set(), set()

    def record(domain, index, raw):
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Invalid {domain} image at {index}")
        key = hashlib.sha256(image.tobytes()).hexdigest()
        if key in seen:
            return None
        seen.add(key)
        h, w = image.shape[:2]
        row = dict(domain=domain, index=index, width=w, height=h, pixel_sha256=key)
        rows.append(row)
        return image, row

    for i, (name, raw) in enumerate(plate_images(plates.read_bytes())):
        fields = name.split("-")
        if len(fields) != 7 or fields[4] in vehicles:
            continue
        result = record("plate", i, raw)
        if result is None:
            continue
        image, row = result
        corners = np.array([p.split(",") for p in fields[3].split("_")], np.int32)
        area = cv2.contourArea(corners)
        if corners.shape != (4, 2) or area <= 0 or (corners < 0).any() or (
                corners >= [row["width"], row["height"]]).any():
            rows.pop()
            continue
        vehicles.add(fields[4])
        row.update(plate_corners=corners.tolist(), plate_fraction=area/image.shape[0]/image.shape[1])
        if len(vehicles) == 250:
            break

    table = pq.read_table(faces)
    for i, name in enumerate(table["filename"].to_pylist()):
        if not name.startswith(("hq_swap_", "swap_")):
            continue
        result = record("face", i, table["image"][i].as_py())
        if result is None:
            continue
        image, row = result
        detector.setInputSize((row["width"], row["height"]))
        _, boxes = detector.detect(image)
        row["face_boxes_xywh"] = [] if boxes is None else boxes[:, :4].tolist()
        if len(rows) - len(vehicles) == 250:
            break
    summary = dict(plates=len(vehicles), faces=len(rows)-len(vehicles),
                   plates_below_one_percent=sum(r.get("plate_fraction", 1) < .01 for r in rows),
                   faces_with_detection=sum(bool(r.get("face_boxes_xywh")) for r in rows))
    (ROOT / "inventory.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=2))
    print(summary)


if __name__ == "__main__":
    main()
