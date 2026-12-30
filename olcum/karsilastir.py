import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import ops


def gercek_maske(etiket, h, w):
    maske = np.zeros((h, w), np.uint8)
    for satir in etiket.read_text().splitlines():
        n = satir.split()[1:]
        if n:
            cv2.fillPoly(maske, [(np.array(n, np.float32).reshape(-1, 2) * [w, h]).astype(np.int32)], 1)
    return maske


def setleri_hazirla(veri, hedef):
    for ad in ("kare", "kesit", "kolaj"):
        (hedef / ad).mkdir(parents=True, exist_ok=True)
    gercek, resimler, maskeler = {}, [], []
    for i, yol in enumerate(sorted((veri / "images/test").glob("*.jpg"))):
        img = cv2.imread(str(yol))
        h, w = img.shape[:2]
        g = gercek_maske(veri / "labels/test" / (yol.stem + ".txt"), h, w)
        resimler.append(img)
        maskeler.append(g)
        cv2.imwrite(str(hedef / "kare" / (yol.stem + ".png")), img)
        gercek["kare", yol.stem] = g
        # test setinin hepsi 416x416, dolguyu da denemek icin her resimden kare olmayan bir kesit aliyorum
        kisa = 200 + 7 * i % 200
        dilim = np.s_[:kisa, :] if i % 2 else np.s_[:, :kisa]
        cv2.imwrite(str(hedef / "kesit" / (yol.stem + ".png")), img[dilim])
        gercek["kesit", yol.stem] = g[dilim]
    # telefon fotografi boyutunu denemek icin 6 resmi yan yana koyup 2997x1999'a buyutuyorum
    for i in range(0, len(resimler) - 5, 6):
        ad = "kolaj_%02d" % (i // 6)
        img, g = (np.vstack([np.hstack(x[i:i + 3]), np.hstack(x[i + 3:i + 6])]) for x in (resimler, maskeler))
        cv2.imwrite(str(hedef / "kolaj" / (ad + ".png")), cv2.resize(img, (2997, 1999)))
        gercek["kolaj", ad] = cv2.resize(g, (2997, 1999), interpolation=cv2.INTER_NEAREST)
    return gercek


def tek_adimli(proto, katsayi, kutular, boyut):
    # ultralytics'in buyuk resimlerde kullandigi yontem, cpp tarafinda da bu var
    yerler, maskeler, _ = ops.process_mask_local(proto, katsayi, kutular, boyut)
    tam = torch.zeros((len(yerler), *boyut), dtype=torch.uint8)
    for i, (x1, y1, x2, y2, grup, sira) in enumerate(yerler.tolist()):
        tam[i, y1:y2, x1:x2] = maskeler[grup][sira, :y2 - y1, :x2 - x1]
    return tam


def python_maske(model, yol, esik, yontem=ops.process_mask_native):
    ops.process_mask_native = yontem
    r = model.predict(yol, conf=esik, retina_masks=True, device="cpu", verbose=False)[0]
    maske = np.zeros(r.orig_shape, np.uint8)
    if r.masks is not None:
        for m in r.masks.data.numpy():
            maske |= (m > 0.5).astype(np.uint8)
    return maske


def iou_dice(a, b):
    kesisim, toplam = int((a & b).sum()), int(a.sum()) + int(b.sum())
    return kesisim, toplam - kesisim, toplam


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("veri", type=Path, help="images/test ve labels/test iceren crack-seg klasoru")
    p.add_argument("--exe", default="build/Release/catlak.exe")
    p.add_argument("--esik", type=float, default=0.25)
    p.add_argument("--gecici", type=Path, default=Path("cikti/karsilastirma"))
    a = p.parse_args()

    gercek = setleri_hazirla(a.veri, a.gecici)
    ozet, satirlar = {}, []
    for tur in ("fp32", "int8"):
        onnx = "model/catlak_%s.onnx" % tur
        model = YOLO(onnx, task="segment")
        for kume in ("kare", "kesit", "kolaj"):
            cikti = a.gecici / ("cpp_%s_%s" % (tur, kume))
            subprocess.run([str(Path(a.exe).resolve()), str(a.gecici / kume), "--model", onnx, "--esik", str(a.esik), "--cikti", str(cikti),
                            "--maske", "--is-parcacigi", "8"], check=True, stdout=subprocess.DEVNULL)
            top = {k: np.zeros(3, np.int64) for k in ("cpp_python", "cpp_gercek", "python_gercek")}
            iouler, farklar, farkli_piksel, ayni_yontem = [], [], [], []
            for yol in sorted((a.gecici / kume).glob("*.png")):
                cpp = (cv2.imread(str(cikti / (yol.stem + "_maske.png")), 0) > 0).astype(np.uint8)
                py, g = python_maske(model, yol, a.esik), gercek[kume, yol.stem]
                for k, (x, y) in {"cpp_python": (cpp, py), "cpp_gercek": (cpp, g), "python_gercek": (py, g)}.items():
                    top[k] += iou_dice(x, y)
                kesisim, birlesim, _ = iou_dice(cpp, py)
                # ikisi de hic catlak bulmadiysa ayni sonucu vermisler demektir
                iouler.append(kesisim / birlesim if birlesim else 1.0)
                farkli_piksel.append(birlesim - kesisim)
                ayni_yontem.append(int((cpp != python_maske(model, yol, a.esik, tek_adimli)).sum()))
                farklar.append(100 * (float(cpp.mean()) - float(py.mean())))
                satirlar.append([tur, kume, yol.stem.split(".")[0], int(cpp.sum()), int(py.sum()), int(g.sum()), farkli_piksel[-1], ayni_yontem[-1]])
            ozet["%s_%s" % (tur, kume)] = {
                "goruntu": len(iouler),
                "birebir_ayni_maske": farkli_piksel.count(0),
                "en_cok_farkli_piksel": max(farkli_piksel),
                "toplam_farkli_piksel": sum(farkli_piksel),
                "ayni_maske_yontemiyle_farkli_piksel": sum(ayni_yontem),
                "maske_iou_ortalama": round(float(np.mean(iouler)), 6),
                "maske_iou_en_dusuk": round(min(iouler), 6),
                "alan_farki_en_buyuk_puan": round(max(map(abs, farklar)), 5),
                "cpp_piksel_iou": round(top["cpp_gercek"][0] / top["cpp_gercek"][1], 4),
                "python_piksel_iou": round(top["python_gercek"][0] / top["python_gercek"][1], 4),
                "cpp_dice": round(2 * top["cpp_gercek"][0] / top["cpp_gercek"][2], 4),
                "python_dice": round(2 * top["python_gercek"][0] / top["python_gercek"][2], 4),
            }
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/dogruluk.json").write_text(json.dumps(ozet, indent=2), encoding="utf-8")
    with open("sonuclar/dogruluk_goruntuler.csv", "w", newline="", encoding="utf-8") as f:
        y = csv.writer(f, lineterminator="\n")
        y.writerow(["model", "kume", "goruntu", "cpp_piksel", "python_piksel", "gercek_piksel", "farkli_piksel", "ayni_yontemle_farkli_piksel"])
        y.writerows(satirlar)
    # ci'da cpp ciktisini bu degerlerle karsilastiriyorum
    model = YOLO("model/catlak_fp32.onnx", task="segment")
    with open("test/beklenen.csv", "w", newline="", encoding="utf-8") as f:
        for yol in sorted(Path("ornekler").glob("*.jpg")):
            f.write('"%s",%.5f\n' % (yol.name, 100 * python_maske(model, yol, a.esik).mean()))
    print(json.dumps(ozet, indent=2))
