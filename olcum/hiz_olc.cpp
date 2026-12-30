#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "catlak.hpp"

template <class Is>
double ortanca_ms(Is is) {
    std::vector<double> sureler;
    for (int i = 0; i < 230; i++) {
        const auto t = std::chrono::steady_clock::now();
        is();
        const std::chrono::duration<double, std::milli> gecen = std::chrono::steady_clock::now() - t;
        // ilk 30 tekrar isinma
        if (i >= 30) sureler.push_back(gecen.count());
    }
    std::sort(sureler.begin(), sureler.end());
    return (sureler[99] + sureler[100]) / 2;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::printf("kullanim: hiz_olc <model> <resim> <is parcacigi>\n");
        return 2;
    }
    Ort::Session model = model_yukle(argv[1], std::atoi(argv[3]));
    std::vector<float> girdi = tensore_cevir(letterbox(resim_oku(argv[2])));

    const double sadece_model = ortanca_ms([&] { calistir(model, girdi); });
    double alan = 0;
    const double uctan_uca = ortanca_ms([&] { alan = alan_yuzdesi(catlak_bul(model, resim_oku(argv[2]), 0.25f)); });
    std::printf("{\"model_ms\": %.2f, \"uctan_uca_ms\": %.2f, \"alan\": %.4f}\n", sadece_model, uctan_uca, alan);
}
