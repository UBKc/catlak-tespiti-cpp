import argparse
import shutil
import tempfile
from pathlib import Path

import onnx
from ultralytics import YOLO

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="../catlak-segmentasyonu", help="modelin egitildigi repo")
    p.add_argument("--cikti", default="model")
    a = p.parse_args()
    repo, cikti = Path(a.repo), Path(a.cikti)
    cikti.mkdir(exist_ok=True)

    # ultralytics onnx dosyasini .pt'nin yanina yaziyor, asil repoya dokunmasin diye kopyada calisiyorum
    with tempfile.TemporaryDirectory() as gecici:
        pt = Path(gecici) / "catlak.pt"
        shutil.copy(repo / "model/catlak_yolo11n_seg.pt", pt)
        fp32 = onnx.load(YOLO(pt).export(format="onnx", imgsz=640, simplify=True, dynamic=False))
    int8 = onnx.load(repo / "optimizasyon/catlak_int8_statik.onnx")

    for ad, model in {"catlak_fp32": fp32, "catlak_int8": int8}.items():
        # aciklama alaninda egitim yaml'inin yerel yolu yaziyordu
        for m in model.metadata_props:
            if m.key == "description":
                m.value = "Ultralytics YOLO11n-seg model trained on crack-seg"
        yol = cikti / (ad + ".onnx")
        onnx.save(model, yol)
        assert b"Users" not in yol.read_bytes(), "modelde yerel yol kalmis"
        print(yol, "%.2f MB" % (yol.stat().st_size / 2 ** 20))
