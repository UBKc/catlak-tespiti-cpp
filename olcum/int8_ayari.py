import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime
from ultralytics import YOLO

from hiz_olc import ortanca_ms
from karsilastir import gercek_maske, iou_dice, python_maske

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("veri", type=Path, help="images/test ve labels/test iceren crack-seg klasoru")
    a = p.parse_args()
    asil_ayar = onnxruntime.SessionOptions
    x = np.random.default_rng(0).random((1, 3, 640, 640), np.float32)
    sonuc = {}
    for ad, dosya, hassas in (("fp32", "fp32", "0"), ("int8_varsayilan", "int8", "0"), ("int8_hassas", "int8", "1")):
        # vnni olmayan islemcide 8 bit carpimlarin toplami 16 bite sigmayabiliyor, bu ayar onu onluyor
        ayar = asil_ayar()
        ayar.intra_op_num_threads = 8
        ayar.add_session_config_entry("session.x64quantprecision", hassas)
        onnxruntime.SessionOptions = lambda ayar=ayar: ayar
        yol = "model/catlak_%s.onnx" % dosya
        model = YOLO(yol, task="segment")
        top = np.zeros(3, np.int64)
        for resim in sorted((a.veri / "images/test").glob("*.jpg")):
            maske = python_maske(model, resim, 0.25)
            top += iou_dice(maske, gercek_maske(a.veri / "labels/test" / (resim.stem + ".txt"), *maske.shape))
        oturum = onnxruntime.InferenceSession(yol, ayar, providers=["CPUExecutionProvider"])
        sonuc[ad] = {"piksel_iou": round(top[0] / top[1], 4), "dice": round(2 * top[0] / top[2], 4),
                     "model_ms": ortanca_ms(lambda: oturum.run(None, {"images": x}))}
        print(ad, sonuc[ad], flush=True)
    Path("sonuclar/int8_ayari.json").write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
