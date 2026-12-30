#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include <opencv2/imgproc.hpp>

#include "catlak.hpp"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace fs = std::filesystem;

const char* KULLANIM =
    "kullanim: catlak <resim ya da klasor> [secenekler]\n"
    "  --model <yol>         varsayilan model/catlak_fp32.onnx\n"
    "  --esik <0-1>          guven esigi, varsayilan 0.25\n"
    "  --cikti <klasor>      varsayilan cikti\n"
    "  --is-parcacigi <n>    varsayilan 0, onnx runtime secer\n"
    "  --maske               siyah beyaz maskeyi de kaydeder\n";

struct Ayarlar {
    fs::path kaynak, model = "model/catlak_fp32.onnx", cikti = "cikti";
    float esik = 0.25f;
    int is_parcacigi = 0;
    bool maske = false;
};

Ayarlar argumanlari_oku(int argc, char** argv) {
    Ayarlar a;
    for (int i = 1; i < argc; i++) {
        const std::string s = argv[i];
        const auto deger = [&] {
            if (i + 1 >= argc) throw std::invalid_argument(s + " icin deger yok");
            return std::string(argv[++i]);
        };
        if (s == "--model") a.model = deger();
        else if (s == "--esik") a.esik = std::stof(deger());
        else if (s == "--cikti") a.cikti = deger();
        else if (s == "--is-parcacigi") a.is_parcacigi = std::stoi(deger());
        else if (s == "--maske") a.maske = true;
        else if (s.rfind("--", 0) == 0 || !a.kaynak.empty()) throw std::invalid_argument("taninmayan arguman: " + s);
        else a.kaynak = s;
    }
    if (a.kaynak.empty()) throw std::invalid_argument("resim ya da klasor vermedin");
    if (!(a.esik >= 0 && a.esik <= 1)) throw std::invalid_argument("esik 0 ile 1 arasinda olmali");
    return a;
}

std::vector<fs::path> resimleri_bul(const fs::path& kaynak) {
    if (!fs::is_directory(kaynak)) return {kaynak};
    std::vector<fs::path> yollar;
    for (const auto& d : fs::directory_iterator(kaynak)) {
        std::string uzanti = d.path().extension().u8string();
        std::transform(uzanti.begin(), uzanti.end(), uzanti.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (uzanti == ".jpg" || uzanti == ".jpeg" || uzanti == ".png" || uzanti == ".bmp") yollar.push_back(d.path());
    }
    std::sort(yollar.begin(), yollar.end());
    return yollar;
}

void boya(cv::Mat& resim, const cv::Mat& maske, const std::string& yazi) {
    const cv::Mat kirmizi(resim.size(), CV_8UC3, cv::Scalar(0, 0, 255));
    cv::Mat karisim;
    cv::addWeighted(resim, 0.5, kirmizi, 0.5, 0, karisim);
    karisim.copyTo(resim, maske);
    cv::putText(resim, yazi, {10, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar::all(255), 2);
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    try {
        const Ayarlar a = argumanlari_oku(argc, argv);
        const bool klasor = fs::is_directory(a.kaynak);
        const std::vector<fs::path> yollar = resimleri_bul(a.kaynak);
        fs::create_directories(a.cikti);
        // cikti ayni adla yaziliyor, asil resimlerin ustune yazmayayim
        if (fs::equivalent(a.cikti, klasor ? a.kaynak : fs::absolute(a.kaynak).parent_path()))
            throw std::invalid_argument("cikti klasoru resimlerin klasoruyle ayni olamaz");

        Ort::Session model = model_yukle(a.model, a.is_parcacigi);
        std::ofstream csv;
        if (klasor) {
            csv.open(a.cikti / "sonuclar.csv");
            csv << "dosya,catlak_alani_yuzde\n";
        }

        int okunamayan = 0;
        for (const fs::path& yol : yollar) {
            const std::string ad = yol.filename().u8string();
            cv::Mat resim = resim_oku(yol);
            if (resim.empty()) {
                std::cerr << ad << "  okunamadi\n";
                okunamayan++;
                continue;
            }
            const cv::Mat maske = catlak_bul(model, resim, a.esik);
            const double alan = alan_yuzdesi(maske);

            char yazi[64];
            std::snprintf(yazi, sizeof yazi, "%.2f%%", alan);
            std::cout << ad << "  catlak alani " << yazi << "\n";
            if (klasor) csv << '"' << ad << "\"," << alan << "\n";
            if (a.maske) resim_yaz(a.cikti / fs::u8path(yol.stem().u8string() + "_maske.png"), maske);
            boya(resim, maske, std::string("catlak alani: ") + yazi);
            resim_yaz(a.cikti / yol.filename(), resim);
        }
        return okunamayan > 0 || yollar.empty() ? 1 : 0;
    } catch (const std::invalid_argument& h) {
        std::cerr << "hata: " << h.what() << "\n" << KULLANIM;
    } catch (const std::exception& h) {
        std::cerr << "hata: " << h.what() << "\n";
    }
    return 2;
}
