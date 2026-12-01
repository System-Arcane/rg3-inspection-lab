"""v6의 누락된 합성 검사 사진과 ID 매칭표를 보완한다.

python v6_images.py --csv labeled_data_v6_20261201.csv --root 사출성형_ID_매칭_이미지
필요: Python 3, Pillow, Node.js 및 sharp. render_rg3.cjs를 이 파일 옆에 둔다.

원래 RG3 RH의 조명·형상·JPEG 인코딩을 사용한다. 제품 ID로 시드를 정하며
양불과 사유는 촬영된 결함 위치가 아닌 교육용 합성 모양을 선택하는 데만 쓴다.
가스는 은색 흐름 자국, 미성형은 짧고 불규칙한 끝, 수축변형은 휨,
플래시는 가장자리에서 국소적으로 삐져나온 얇은 수지 모양을 가정한다.
기존 JPG와 옛 분할은 유지한다. v6의 세 학습·시험 분할은 모델 코드가 결정한다.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


PATTERNS = {
    ("Y", ""): "none",
    ("N", "가스"): "gas_mark",
    ("N", "미성형"): "short_shot",
    ("N", "수축변형"): "shrinkage_warp",
    ("N", "플래시"): "flash",
}


def read_csv(data):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    rows = {}
    for row in reader:
        uid = row["_id"]
        if not re.fullmatch(r"[0-9a-f]{24}", uid) or uid in rows:
            raise ValueError(f"ID가 중복되거나 올바르지 않습니다: {uid}")
        rows[uid] = row
    return rows, reader.fieldnames


def image_hash(path):
    with Image.open(path) as img:
        if img.format != "JPEG" or img.size != (1280, 1024) or img.mode != "RGB":
            raise ValueError(f"RG3 검사 사진 형식이 다릅니다: {path}")
        img.verify()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def update(csv_path, root):
    root = root.resolve()
    manifest = root / "ID_이미지_매칭표.csv"
    products, _ = read_csv(csv_path.read_bytes())
    original = manifest.read_bytes()
    prior, fields = read_csv(original)
    image_dir = root / "images"
    image_dir.mkdir(exist_ok=True)
    pending = []
    hashes = {}
    for uid, row in products.items():
        if row["PART_NAME"] != "RG3 MOLD'G W/SHLD, RH" or row["image_path"] != f"images/{uid}.jpg":
            raise ValueError(f"제품 또는 사진 경로가 다릅니다: {uid}")
        pattern = PATTERNS[row["PassOrFail"], row["Reason"]]
        entry = prior.get(uid)
        if entry and any(row[key] != entry[key] for key in ("PART_NAME", "PassOrFail", "Reason", "image_path")):
            raise ValueError(f"기존 매칭표와 분류 정보가 다릅니다: {uid}")
        path = image_dir / (uid + ".jpg")
        if path.exists():
            hashes[uid] = image_hash(path)
            if entry and entry["sha256"] != hashes[uid]:
                raise ValueError(f"기존 매칭표와 사진 해시가 다릅니다: {uid}")
        else:
            pending.append({"_id": uid, "PART_NAME": row["PART_NAME"],
                            "PassOrFail": row["PassOrFail"], "synthetic_pattern": pattern})
    new_ids = [uid for uid in products if uid not in prior]
    with TemporaryDirectory(prefix=".rg3-images-", dir=root) as tmp:
        stage = Path(tmp)
        if pending:
            subprocess.run(["node", str(Path(__file__).with_name("render_rg3.cjs")), str(stage)],
                           input=json.dumps(pending, ensure_ascii=False).encode("utf8"), check=True)
        for sample in pending:
            uid = sample["_id"]
            hashes[uid] = image_hash(stage / (uid + ".jpg"))
            if uid in prior and prior[uid]["sha256"] != hashes[uid]:
                raise ValueError(f"재생성한 파일이 기존 해시와 다릅니다: {uid}")
        if len(set(hashes.values())) != len(products):
            raise ValueError("동일한 JPEG 내용이 서로 다른 제품에 할당됐습니다.")
        appended = io.StringIO(newline="")
        writer = csv.DictWriter(appended, fieldnames=fields)
        for uid in new_ids:
            row = products[uid]
            entry = {key: row[key] for key in ("_id","image_path","PassOrFail","Reason","EQUIP_CD","PART_NAME","TimeStamp")}
            entry.update(split="", csv_row_count=1, sha256=hashes[uid])
            writer.writerow(entry)
        if manifest.read_bytes() != original:
            raise RuntimeError("검사하는 동안 원래 매칭표가 변경됐습니다. 다시 실행하세요.")
        if new_ids:
            updated = stage / manifest.name
            separator = b"" if original.endswith((b"\n", b"\r")) else b"\r\n"
            updated.write_bytes(original + separator + appended.getvalue().encode("utf8"))
        for sample in pending:
            name = sample["_id"] + ".jpg"
            # 불완전한 JPG를 노출하거나 기존 파일을 덮어쓰지 않는다.
            os.link(stage / name, image_dir / name)
        if new_ids:
            os.replace(updated, manifest)
    print(f"v6 ID {len(products)}개 / 기존 이미지 {len(products)-len(pending)}개 / "
          f"생성 {len(pending)}개 / 매칭표 {len(prior)+len(new_ids)}행")
    print(dict(Counter(products[s["_id"]]["Reason"] or "양품" for s in pending)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    update(args.csv, args.root)
