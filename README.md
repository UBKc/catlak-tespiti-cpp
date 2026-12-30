# C++ ile Çatlak Tespiti

*A small C++17 command-line tool that runs my YOLO11n-seg crack segmentation model with ONNX Runtime and OpenCV, without Python. Letterbox, NMS and mask decoding are written by hand; on the 112 test images the masks are pixel-identical to Ultralytics' Python output. Model time is the same in both languages (about 42 ms on a laptop CPU); end to end, C++ is about 8% faster.*

[Çatlak segmentasyonu](https://github.com/UBKc/catlak-segmentasyonu) projesinde modeli Python'da eğitmiştim. Çatlak tespitini sahada kullanan bir cihazda ya da programda ise Python, PyTorch ve Ultralytics'i kurmak çoğu zaman istenmiyor. Bu projede aynı modeli sadece C++ ile çalıştırdım. Yeni model eğitmedim; asıl iş, Python tarafında Ultralytics'in benim yerime yaptığı adımları C++'ta yazmak ve sonucun gerçekten aynı olduğunu ölçmekti.

Program çatlağı kırmızıya boyuyor ve görüntünün yüzde kaçının çatlak olduğunu yazıyor:

| | | |
|---|---|---|
| ![1616](ornekler/1616.jpg) | ![1675](ornekler/1675.jpg) | ![1686](ornekler/1686.jpg) |
| ![1616 sonuç](sonuclar/ornek/1616.jpg) | ![1675 sonuç](sonuclar/ornek/1675.jpg) | ![1686 sonuç](sonuclar/ornek/1686.jpg) |

## Nasıl çalışıyor

1. **Letterbox:** resim oranı bozulmadan 640x640'a sığdırılıyor, boş kalan yer 114 gri ile dolduruluyor.
2. **Model:** ONNX Runtime iki çıktı veriyor. `output0` 8400 aday kutu (4 koordinat, 1 skor, 32 katsayı), `output1` 32 tane 160x160 prototip maske.
3. **NMS:** skoru eşiğin altında kalanlar atılıyor, birbiriyle IoU'su 0,5'ten fazla çakışan kutulardan skoru yüksek olan kalıyor.
4. **Maske:** her kutunun 32 katsayısı prototiplerle çarpılıp toplanıyor. Sonuç, kutunun içindeki her piksel için 160x160 haritadan örnekleniyor; sıfırdan büyükse piksel çatlak.
5. **Alan:** maskeler birleştirilip sayılıyor, üst üste binen piksel iki kez sayılmıyor.

## Veri

Karşılaştırmayı [Ultralytics Crack Segmentation](https://docs.ultralytics.com/datasets/segment/crack-seg/) setinin 112 test görüntüsünde yaptım (kamu malı). `ornekler/` klasöründeki üç resim de bu setten. Test görüntülerinin hepsi 416x416 kare olduğu için gri dolgu hiç devreye girmiyordu. Bu yüzden aynı görüntülerden iki küme daha ürettim: her birinden kare olmayan bir **kesit** (112 tane) ve altısını yan yana koyup 2997x1999'a büyüttüğüm **kolajlar** (18 tane).

## Sonuçlar

### Doğruluk

C++ programını ve Ultralytics'i **aynı ONNX dosyasıyla**, aynı eşikle (0,25) çalıştırdım (`olcum/karsilastir.py`):

| Model | Küme | Maskesi birebir aynı | C++ ve Python maskesinin IoU'su | Alan farkı, en büyük |
|---|---|---|---|---|
| FP32 | 112 test görüntüsü | **112 / 112** | 1,0000 | 0 |
| FP32 | 112 kesit | 23 / 112 | 0,9962 | 0,033 puan |
| FP32 | 18 kolaj | 18 / 18 | 1,0000 | 0 |
| INT8 | 112 test görüntüsü | **112 / 112** | 1,0000 | 0 |
| INT8 | 112 kesit | 24 / 112 | 0,9958 | 0,028 puan |
| INT8 | 18 kolaj | 18 / 18 | 1,0000 | 0 |

Kesitlerdeki farkın sebebi Ultralytics'in iki ayrı maske yöntemi kullanması. Küçük resimlerde haritayı önce büyütüp dolguyu kesiyor, sonra asıl boyuta getiriyor; büyük resimlerde tek adımda örnekliyor. Ben C++'ta sadece tek adımlı olanı yazdım. Python'u da küçük resimlerde o yönteme zorlayınca fark bütün kümelerde **0 piksele** iniyor.

Gerçek etiketlere göre, 112 test görüntüsünün bütün pikselleri:

| Model | C++ piksel IoU | Python piksel IoU | C++ Dice | Python Dice |
|---|---|---|---|---|
| FP32 | 0,636 | 0,636 | 0,778 | 0,778 |
| INT8 | 0,598 | 0,598 | 0,749 | 0,749 |

FP32 değerleri eğitim reposundaki PyTorch sonucuyla da aynı (0,636 ve 0,778).

### Hız

Aynı bilgisayar (Ryzen 7 6800H, işlemcide), aynı ONNX dosyası, iki tarafta da ONNX Runtime 1.32.0 ve 8 iş parçacığı. 30 ısınma ve 200 tekrarın ortancası; C++ ve Python'u sırayla üçer tur çalıştırdım, tablodaki değer üç turun ortancası (`olcum/hiz_olc.py`):

| Model | | C++ | Python |
|---|---|---|---|
| FP32 | sadece model | 42,1 ms | 41,8 ms |
| FP32 | uçtan uca | **48,1 ms** | 52,0 ms |
| INT8 | sadece model | 31,9 ms | 31,4 ms |
| INT8 | uçtan uca | **37,9 ms** | 41,2 ms |

Uçtan uca süre: resmi diskten okuma, letterbox, model, NMS, maske ve alan hesabı. Python tarafında bu işi Ultralytics'in `predict` fonksiyonu yapıyor. Sonuç resmini kaydetmek iki tarafta da ölçüme dahil değil.

### INT8 neden daha çok kaybettiriyor?

INT8 modelin piksel IoU'su bu bilgisayarda 0,636'dan 0,598'e düştü. ONNX Runtime'ın `session.x64quantprecision` ayarını açınca bir kısmı geri geldi (`olcum/int8_ayari.py`):

| Model | Piksel IoU | Dice | Model süresi |
|---|---|---|---|
| FP32 | 0,636 | 0,778 | 40,8 ms |
| INT8, varsayılan ayar | 0,598 | 0,749 | 30,9 ms |
| INT8, hassas ayar | 0,619 | 0,765 | 40,1 ms |

Bu ayar, VNNI komutları olmayan işlemcilerde 8 bitlik çarpımların toplamı 16 bite sığmayınca oluşan hatayı önlüyor. Benim işlemcimde VNNI yok, yani kaybın bir kısmı modelden değil işlemciden geliyor. Ama hassas ayarda INT8'in hız kazancı kalmadığı için programda açmadım. Bu işlemcide doğruluk önemliyse FP32, hız önemliyse INT8 kullanmak mantıklı.

## Çıkardığım sonuçlar

- **C++ modeli hızlandırmıyor.** Model süresi iki dilde neredeyse aynı, çünkü iki tarafta da işi aynı ONNX Runtime yapıyor. C++ sadece modelin etrafındaki adımlarda kazandırdı: uçtan uca yaklaşık %8. C++'ın bana asıl faydası hız değil, programın Python, PyTorch ve Ultralytics kurulmadan çalışması.
- **Aynı model dosyası aynı sonucu garanti etmiyor.** Asıl iş modelin dışındaki adımlarda. Mesela Ultralytics NMS eşiğini doğrulamada 0,7, tahminde 0,5 alıyor. Kaynak koda bakmadan 0,7 yazsaydım kutular farklı çıkabilirdi.
- **Yuvarlama bile fark ediyor.** Python'un `round` fonksiyonu tam buçukları çift sayıya yuvarlıyor (360,5 → 360), C++'ın `std::round` fonksiyonu yukarı (361). Bu, letterbox'ta resmi bir piksel kaydırırdı. `std::nearbyint` kullandım ve bu durumu birim testine koydum.
- **Çift doğrusal örneklemeyi kendim yazmak kodu kısalttı.** Haritayı büyütüp kesmek yerine sadece kutunun içindeki pikselleri hesaplamak hem daha az satır hem de büyük resimde gereksiz iş yapmıyor.

## Yaptığım hatalar

- **İlk maske kodum büyük resimlerde Python'dan sapıyordu.** Ultralytics'in küçük resim yöntemini taklit etmiştim. 112 test görüntüsünün 111'inde maske birebir aynı çıkınca iş bitti sandım. Sonra 12 büyük resimle denedim, iki maskenin IoU'su 0,988 ile 0,996 arasına düştü. Test setindeki bütün resimlerin aynı boyda olması bunu gizliyormuş. Tek adımlı yönteme geçince fark sıfırlandı; kesit ve kolaj kümelerini de bu yüzden karşılaştırmaya kalıcı olarak ekledim.
- **İlk sürüm Ubuntu'da derlenmedi.** Sadece Windows'ta denemiştim, GitHub Actions yakaladı. ONNX Runtime'ın Linux paketindeki CMake dosyası, pakette olmayan `lib64` klasörünü gösteriyor. Kütüphaneyi `CMakeLists.txt` içinde kendim tanıtınca iki sistemde de aynı yol çalıştı.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `src/catlak.cpp`, `src/catlak.hpp` | letterbox, model, NMS, maske ve alan hesabı |
| `src/ana.cpp` | komut satırı, klasör gezme, boyama, CSV |
| `test/testler.cpp` | letterbox, NMS ve alan için birim testleri |
| `test/beklenen.csv` | örnek resimlerde Python'un bulduğu alanlar, CI bunlarla karşılaştırıyor |
| `olcum/model_hazirla.py` | FP32 ONNX'i `.pt` dosyasından üretiyor, iki modelin metadata'sını temizliyor |
| `olcum/karsilastir.py` | C++ ve Python çıktılarını piksel piksel karşılaştırıyor |
| `olcum/hiz_olc.cpp`, `olcum/hiz_olc.py` | hız ölçümü |
| `olcum/int8_ayari.py` | INT8 modelin hassas ayarla doğruluğu ve hızı |
| `model/` | `catlak_fp32.onnx` (11,1 MB) ve `catlak_int8.onnx` (3,4 MB) |
| `sonuclar/` | ölçüm sonuçları ve örnek çıktılar |
| `.github/workflows/derle.yml` | Windows ve Ubuntu'da derleme, testler ve örnek resimlerle çalıştırma |

## Çalıştırma

ONNX Runtime 1.32.0'ı CMake kendisi indiriyor. OpenCV 5.1.0'ı bir kere kurmak gerekiyor.

**Windows:** Visual Studio 2022'de "C++ ile masaüstü geliştirme" paketi kurulu olmalı. Başlat menüsünden "Developer PowerShell for VS 2022"yi açıp repo klasöründe:

```powershell
curl.exe -L -o opencv.exe https://github.com/opencv/opencv/releases/download/5.1.0/opencv-5.1.0-windows.exe
Start-Process -Wait .\opencv.exe -ArgumentList "-okutuphane", "-y"
cmake -S . -B build "-DOpenCV_DIR:PATH=kutuphane/opencv/build"
cmake --build build --config Release
ctest --test-dir build -C Release
.\build\Release\catlak.exe ornekler
```

**Ubuntu 24.04:** `g++`, `cmake` ve `ninja-build` kurulu olmalı. OpenCV'nin sadece gereken üç modülünü kaynaktan derliyorum:

```bash
curl -L https://github.com/opencv/opencv/archive/refs/tags/5.1.0.tar.gz | tar xz
cmake -S opencv-5.1.0 -B opencv-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_LIST=core,imgproc,imgcodecs \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_opencv_apps=OFF -DCMAKE_INSTALL_PREFIX=$PWD/kutuphane/opencv
cmake --build opencv-build --target install
cmake -S . -B build -DOpenCV_DIR:PATH=kutuphane/opencv/lib/cmake/opencv5
cmake --build build
ctest --test-dir build
./build/catlak ornekler
```

Kullanım:

```
catlak duvar.jpg                      çatlağı boyayıp cikti/duvar.jpg olarak kaydeder, alan yüzdesini yazar
catlak klasor/                        klasördeki bütün resimleri işler, cikti/sonuclar.csv yazar
catlak klasor/ --esik 0.4             güven eşiği (varsayılan 0.25)
catlak klasor/ --model model/catlak_int8.onnx
catlak klasor/ --cikti baska_klasor
catlak klasor/ --is-parcacigi 4       varsayılan 0, sayıyı ONNX Runtime seçer
catlak klasor/ --maske                siyah beyaz maskeyi de kaydeder
```

Ölçümleri tekrarlamak için (veri setini ve `.pt` dosyasını [catlak-segmentasyonu](https://github.com/UBKc/catlak-segmentasyonu) reposundan alıyorum, yan yana klonlanmış olmalı):

```
pip install -r olcum/requirements.txt
python olcum/model_hazirla.py
python olcum/karsilastir.py ../catlak-segmentasyonu/data/catlak
python olcum/hiz_olc.py
python olcum/int8_ayari.py ../catlak-segmentasyonu/data/catlak
```

## Lisans

AGPL-3.0, çünkü model Ultralytics ile eğitildi ve Ultralytics AGPL-3.0 lisanslı. Veri seti kamu malı. OpenCV Apache-2.0, ONNX Runtime MIT lisanslı; ikisi de repoda yok, derlerken indiriliyor.
