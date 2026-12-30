#include "catlak.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

// cv::imread windows'ta turkce karakterli yolu acamiyor, dosyayi kendim okuyup cozduruyorum
cv::Mat resim_oku(const std::filesystem::path& yol) {
    std::ifstream dosya(yol, std::ios::binary);
    std::vector<char> veri((std::istreambuf_iterator<char>(dosya)), std::istreambuf_iterator<char>());
    if (veri.empty()) return {};
    return cv::imdecode(veri, cv::IMREAD_COLOR);
}

void resim_yaz(const std::filesystem::path& yol, const cv::Mat& resim) {
    std::vector<uchar> veri;
    cv::imencode(yol.extension().string(), resim, veri);
    std::ofstream dosya(yol, std::ios::binary);
    dosya.write(reinterpret_cast<const char*>(veri.data()), static_cast<std::streamsize>(veri.size()));
    if (!dosya) throw std::runtime_error("dosya yazilamadi: " + yol.u8string());
}

// resmin 640x640 tuvalde kapladigi yer, geri kalani dolgu
cv::Rect yerlesim_hesapla(cv::Size boyut) {
    const double oran = std::min(double(GIRDI) / boyut.height, double(GIRDI) / boyut.width);
    // nearbyint tam bucuklari python'daki round gibi cift sayiya yuvarliyor, std::round yukari yuvarlardi
    const int w = std::max(int(std::nearbyint(boyut.width * oran)), 1);
    const int h = std::max(int(std::nearbyint(boyut.height * oran)), 1);
    return {(GIRDI - w) / 2, (GIRDI - h) / 2, w, h};
}

cv::Mat letterbox(const cv::Mat& resim) {
    const cv::Rect yer = yerlesim_hesapla(resim.size());
    cv::Mat tuval(GIRDI, GIRDI, CV_8UC3, cv::Scalar::all(114));
    cv::resize(resim, tuval(yer), yer.size(), 0, 0, cv::INTER_LINEAR);
    return tuval;
}

// opencv bgr ve hwc tutuyor, model rgb ve chw istiyor
std::vector<float> tensore_cevir(const cv::Mat& tuval) {
    const int n = GIRDI * GIRDI;
    std::vector<float> girdi(3 * n);
    const uchar* p = tuval.ptr<uchar>();
    for (int i = 0; i < n; i++)
        for (int k = 0; k < 3; k++)
            girdi[k * n + i] = p[3 * i + 2 - k] / 255.0f;
    return girdi;
}

Ort::Session model_yukle(const std::filesystem::path& yol, int is_parcacigi) {
    // ortam oturumdan once silinmemeli
    static Ort::Env ortam(ORT_LOGGING_LEVEL_WARNING, "catlak");
    Ort::SessionOptions ayar;
    ayar.SetIntraOpNumThreads(is_parcacigi);
    return Ort::Session(ortam, yol.c_str(), ayar);
}

std::vector<Ort::Value> calistir(Ort::Session& model, std::vector<float>& girdi) {
    const std::array<int64_t, 4> boyut{1, 3, GIRDI, GIRDI};
    const auto bellek = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const auto tensor = Ort::Value::CreateTensor<float>(bellek, girdi.data(), girdi.size(), boyut.data(), boyut.size());
    const char* girdi_adi[] = {"images"};
    const char* cikti_adi[] = {"output0", "output1"};
    return model.Run(Ort::RunOptions{nullptr}, girdi_adi, &tensor, 1, cikti_adi, 2);
}

// cikti 37x8400: her sutun bir aday, satirlar cx cy w h skor ve 32 katsayi
std::vector<Kutu> kutulari_oku(const float* cikti, float esik) {
    std::vector<Kutu> kutular;
    for (int i = 0; i < ADAY; i++) {
        const auto satir = [&](int s) { return cikti[s * ADAY + i]; };
        if (satir(4) <= esik) continue;
        const float w = satir(2) / 2, h = satir(3) / 2;
        Kutu k{satir(0) - w, satir(1) - h, satir(0) + w, satir(1) + h, satir(4), {}};
        for (int j = 0; j < KATSAYI; j++) k.katsayi[j] = satir(5 + j);
        kutular.push_back(k);
    }
    return kutular;
}

float iou(const Kutu& a, const Kutu& b) {
    const float w = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float h = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float kesisim = w * h;
    return kesisim / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - kesisim);
}

// en yuksek skorludan basliyorum, kalanlarla fazla cakisan kutuyu almiyorum
std::vector<Kutu> nms(std::vector<Kutu> kutular, float iou_esigi) {
    std::stable_sort(kutular.begin(), kutular.end(), [](const Kutu& a, const Kutu& b) { return a.skor > b.skor; });
    std::vector<Kutu> kalan;
    for (const Kutu& k : kutular) {
        const bool cakisiyor = std::any_of(kalan.begin(), kalan.end(),
                                           [&](const Kutu& s) { return iou(s, k) > iou_esigi; });
        if (!cakisiyor) kalan.push_back(k);
    }
    return kalan;
}

cv::Mat maske_olustur(const std::vector<Kutu>& kutular, float* proto, cv::Size boyut) {
    const cv::Rect yer = yerlesim_hesapla(boyut);
    const float oran_x = float(yer.width) / boyut.width, oran_y = float(yer.height) / boyut.height;

    // kutu kenarini 640'lik tuvalden asil resme tasiyorum
    const auto resimde = [](float v, int dolgu, float oran, int boy) {
        return int(std::ceil(std::clamp((v - dolgu) / oran, 0.0f, float(boy))));
    };
    // resimdeki pikselin 160'lik haritadaki yeri, dolgu kenara karismasin diye icerikle sinirli
    const auto haritada = [](int p, int dolgu, float oran, int icerik) {
        const float tuvalde = (p + 0.5f) * oran + dolgu;
        return std::min(std::max(tuvalde, dolgu + 2.0f), dolgu + icerik - 2.0f) / 4 - 0.5f;
    };

    cv::Mat maske = cv::Mat::zeros(boyut, CV_8U);
    for (const Kutu& k : kutular) {
        // maske = 32 prototipin katsayilarla agirlikli toplami
        cv::Mat harita = cv::Mat::zeros(PROTO, PROTO, CV_32F);
        for (int i = 0; i < KATSAYI; i++)
            cv::scaleAdd(cv::Mat(PROTO, PROTO, CV_32F, proto + i * PROTO * PROTO), k.katsayi[i], harita, harita);

        const int x1 = resimde(k.x1, yer.x, oran_x, boyut.width), x2 = resimde(k.x2, yer.x, oran_x, boyut.width);
        const int y1 = resimde(k.y1, yer.y, oran_y, boyut.height), y2 = resimde(k.y2, yer.y, oran_y, boyut.height);
        for (int y = y1; y < y2; y++) {
            const float hy = haritada(y, yer.y, oran_y, yer.height);
            const int sy = int(hy);
            const float *ust = harita.ptr<float>(sy), *alt = harita.ptr<float>(std::min(sy + 1, PROTO - 1));
            uchar* satir = maske.ptr<uchar>(y);
            for (int x = x1; x < x2; x++) {
                const float hx = haritada(x, yer.x, oran_x, yer.width);
                const int sol = int(hx), sag = std::min(sol + 1, PROTO - 1);
                // dort komsudan cift dogrusal ornekleme
                const float u = ust[sol] + (hx - sol) * (ust[sag] - ust[sol]);
                const float a = alt[sol] + (hx - sol) * (alt[sag] - alt[sol]);
                // sifirdan buyuk olmasi sigmoid sonrasi 0,5'ten buyuk olmasiyla ayni
                if (u + (hy - sy) * (a - u) > 0) satir[x] = 255;
            }
        }
    }
    return maske;
}

double alan_yuzdesi(const cv::Mat& maske) {
    return 100.0 * cv::countNonZero(maske) / double(maske.total());
}

cv::Mat catlak_bul(Ort::Session& model, const cv::Mat& resim, float esik) {
    std::vector<float> girdi = tensore_cevir(letterbox(resim));
    std::vector<Ort::Value> cikti = calistir(model, girdi);
    const std::vector<Kutu> kutular = nms(kutulari_oku(cikti[0].GetTensorData<float>(), esik), NMS_ESIGI);
    return maske_olustur(kutular, cikti[1].GetTensorMutableData<float>(), resim.size());
}
