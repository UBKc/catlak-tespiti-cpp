import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
from ultralytics import YOLO


def ortanca_ms(islem):
    sureler = []
    for i in range(230):
        t = time.perf_counter()
        islem()
        # ilk 30 tekrar isinma
        if i >= 30:
            sureler.append(1000 * (time.perf_counter() - t))
    return round(statistics.median(sureler), 2)


def python_olc(onnx, resim, is_parcacigi):
    ayar = onnxruntime.SessionOptions()
    ayar.intra_op_num_threads = is_parcacigi
    oturum = onnxruntime.InferenceSession(onnx, ayar, providers=["CPUExecutionProvider"])
    img = cv2.resize(cv2.imread(resim), (640, 640))
    x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255
    model_ms = ortanca_ms(lambda: oturum.run(None, {"images": x}))

    model = YOLO(onnx, task="segment")

    def uctan_uca():
        r = model.predict(resim, conf=0.25, retina_masks=True, device="cpu", verbose=False)[0]
        maske = np.zeros(r.orig_shape, np.uint8)
        if r.masks is not None:
            for m in r.masks.data.numpy():
                maske |= (m > 0.5).astype(np.uint8)
        return 100 * cv2.countNonZero(maske) / maske.size

    alan = uctan_uca()
    # ultralytics is parcacigi sayisini kendi seciyor, cpp ile ayni mi diye bakiyorum
    secilen = model.predictor.model.backend.session.get_session_options().intra_op_num_threads
    assert secilen == is_parcacigi, "ultralytics %d is parcacigi kullaniyor" % secilen
    return {"model_ms": model_ms, "uctan_uca_ms": ortanca_ms(uctan_uca), "alan": round(alan, 4)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exe", default="build/Release/hiz_olc.exe")
    p.add_argument("--resim", default="ornekler/1675.jpg")
    p.add_argument("--is-parcacigi", type=int, default=8)
    p.add_argument("--tur", type=int, default=3)
    p.add_argument("--python-olc", help="tek bir modeli bu surecte olcer")
    a = p.parse_args()
    if a.python_olc:
        print(json.dumps(python_olc(a.python_olc, a.resim, a.is_parcacigi)))
        sys.exit()

    # her olcum ayri surecte, cpp ve python sirayla
    olcumler = {}
    for tur in range(a.tur):
        for ad in ("fp32", "int8"):
            onnx = "model/catlak_%s.onnx" % ad
            komutlar = {
                "cpp": [str(Path(a.exe).resolve()), onnx, a.resim, str(a.is_parcacigi)],
                "python": [sys.executable, __file__, "--python-olc", onnx, "--resim", a.resim, "--is-parcacigi", str(a.is_parcacigi)],
            }
            for dil, komut in komutlar.items():
                cikti = subprocess.run(komut, check=True, capture_output=True, text=True).stdout
                olcumler.setdefault(ad + "_" + dil, []).append(json.loads(cikti.splitlines()[-1]))
                print(tur + 1, ad, dil, olcumler[ad + "_" + dil][-1], flush=True)

    sonuc = {"is_parcacigi": a.is_parcacigi, "resim": a.resim, "onnxruntime": onnxruntime.__version__}
    for ad, liste in olcumler.items():
        sonuc[ad] = {k: {"ortanca": statistics.median(o[k] for o in liste), "turlar": [o[k] for o in liste]}
                     for k in ("model_ms", "uctan_uca_ms")}
        sonuc[ad]["alan"] = sorted({o["alan"] for o in liste})
    Path("sonuclar/hiz.json").write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
