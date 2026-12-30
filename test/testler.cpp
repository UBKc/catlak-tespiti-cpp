#include <cmath>
#include <cstdio>

#include "catlak.hpp"

int hata = 0;

void kontrol(bool dogru, const char* ne) {
    std::printf("%s  %s\n", dogru ? "gecti" : "KALDI", ne);
    if (!dogru) hata++;
}

Kutu kutu(float x1, float y1, float x2, float y2, float skor) {
    Kutu k{x1, y1, x2, y2, skor, {}};
    k.katsayi[0] = 1.0f;
    return k;
}

void letterbox_testi() {
    kontrol(yerlesim_hesapla({416, 416}) == cv::Rect(0, 0, 640, 640), "kare resimde dolgu yok");
    // beklenen degerleri ultralytics'in letterbox_span fonksiyonundan aldim
    kontrol(yerlesim_hesapla({416, 300}) == cv::Rect(0, 89, 640, 462), "yatay resimde dolgu altta ve ustte");
    kontrol(yerlesim_hesapla({300, 416}) == cv::Rect(89, 0, 462, 640), "dikey resimde dolgu yanlarda");
    kontrol(yerlesim_hesapla({1280, 721}) == cv::Rect(0, 140, 640, 360), "360,5 cift sayiya yuvarlaniyor");
    kontrol(yerlesim_hesapla({3000, 1}) == cv::Rect(0, 319, 640, 1), "cok ince resim en az 1 piksel kaliyor");

    const cv::Mat tuval = letterbox(cv::Mat(300, 416, CV_8UC3, cv::Scalar(10, 20, 30)));
    kontrol(tuval.at<cv::Vec3b>(88, 0) == cv::Vec3b(114, 114, 114), "dolgu 114 gri");
    kontrol(tuval.at<cv::Vec3b>(89, 0) == cv::Vec3b(10, 20, 30), "resim dolgudan hemen sonra basliyor");
    kontrol(tuval.at<cv::Vec3b>(551, 0) == cv::Vec3b(114, 114, 114), "alttaki dolgu dogru yerde");

    const std::vector<float> girdi = tensore_cevir(tuval);
    const int n = GIRDI * GIRDI, i = 89 * GIRDI;
    kontrol(girdi[i] == 30 / 255.0f && girdi[n + i] == 20 / 255.0f && girdi[2 * n + i] == 10 / 255.0f, "bgr rgb'ye donuyor");
}

void nms_testi() {
    const Kutu a = kutu(0, 0, 10, 10, 0.6f), b = kutu(5, 0, 15, 10, 0.9f), c = kutu(1, 0, 11, 10, 0.8f);
    kontrol(std::abs(iou(a, b) - 1 / 3.0f) < 1e-6f, "yarisi ortak iki kutunun iou'su 1/3");
    kontrol(iou(a, kutu(20, 20, 30, 30, 1)) == 0, "ayrik kutularin iou'su 0");

    const auto kalan = nms({a, b, c}, 0.5f);
    kontrol(kalan.size() == 2 && kalan[0].skor == 0.9f && kalan[1].skor == 0.8f, "cakisanlardan yuksek skorlu kaliyor");
    // iou tam 0,5: esikten buyuk degil, ikisi de kalmali
    kontrol(nms({kutu(0, 0, 10, 10, 0.9f), kutu(0, 0, 10, 5, 0.8f)}, 0.5f).size() == 2, "iou esige esitse kutu silinmiyor");
    kontrol(nms({}, 0.5f).empty(), "kutu yoksa sonuc bos");

    std::vector<float> cikti(37 * ADAY, 0.0f);
    const float ornek[] = {100, 50, 20, 10, 0.7f};
    for (int s = 0; s < 5; s++) cikti[s * ADAY + 3] = ornek[s];
    cikti[4 * ADAY + 7] = 0.25f;
    const auto okunan = kutulari_oku(cikti.data(), 0.25f);
    kontrol(okunan.size() == 1 && okunan[0].x1 == 90 && okunan[0].y2 == 55, "merkez ve boydan koseye ceviriyor, esige esit olani almiyor");
}

void alan_testi() {
    cv::Mat maske = cv::Mat::zeros(10, 10, CV_8U);
    kontrol(alan_yuzdesi(maske) == 0, "bos maske %0");
    maske(cv::Rect(0, 0, 5, 5)) = 255;
    kontrol(alan_yuzdesi(maske) == 25, "100 pikselin 25'i %25");

    // ilk prototip her yerde pozitif, yani maske kutunun kendisi oluyor
    std::vector<float> proto(KATSAYI * PROTO * PROTO, 1.0f);
    const cv::Size boyut(640, 640);
    maske = maske_olustur({kutu(0, 0, 320, 320, 1), kutu(160, 0, 480, 320, 1)}, proto.data(), boyut);
    kontrol(cv::countNonZero(maske) == 480 * 320, "ust uste binen pikseller bir kez sayiliyor");
    maske = maske_olustur({kutu(1.2f, 0, 3.0f, 1, 1)}, proto.data(), boyut);
    kontrol(cv::countNonZero(maske) == 1 && maske.at<uchar>(0, 2) == 255, "kesirli kutu kenari yukari yuvarlaniyor");

    // 416x300 resim tuvalde 89 ile 551 arasinda
    maske = maske_olustur({kutu(0, 0, 640, 640, 1)}, proto.data(), {416, 300});
    kontrol(maske.size() == cv::Size(416, 300) && alan_yuzdesi(maske) == 100, "maske asil resim boyutuna donuyor");
    maske = maske_olustur({kutu(0, 0, 640, 320, 1)}, proto.data(), {416, 300});
    kontrol(alan_yuzdesi(maske) == 50, "dolgu cikarilinca ust yari %50");
}

int main() {
    letterbox_testi();
    nms_testi();
    alan_testi();
    std::printf("%s\n", hata ? "hata var" : "butun testler gecti");
    return hata ? 1 : 0;
}
