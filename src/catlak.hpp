#pragma once

#include <array>
#include <filesystem>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

constexpr int GIRDI = 640;      // modelin girdisi 640x640
constexpr int ADAY = 8400;      // modelin verdigi aday kutu sayisi
constexpr int PROTO = 160;      // prototip maskeler 160x160
constexpr int KATSAYI = 32;     // prototip sayisi
constexpr float NMS_ESIGI = 0.5f;

struct Kutu {
    float x1, y1, x2, y2, skor;
    std::array<float, KATSAYI> katsayi;
};

cv::Mat resim_oku(const std::filesystem::path& yol);
void resim_yaz(const std::filesystem::path& yol, const cv::Mat& resim);

cv::Rect yerlesim_hesapla(cv::Size boyut);
cv::Mat letterbox(const cv::Mat& resim);
std::vector<float> tensore_cevir(const cv::Mat& tuval);

Ort::Session model_yukle(const std::filesystem::path& yol, int is_parcacigi);
std::vector<Ort::Value> calistir(Ort::Session& model, std::vector<float>& girdi);

std::vector<Kutu> kutulari_oku(const float* cikti, float esik);
float iou(const Kutu& a, const Kutu& b);
std::vector<Kutu> nms(std::vector<Kutu> kutular, float iou_esigi);
cv::Mat maske_olustur(const std::vector<Kutu>& kutular, float* proto, cv::Size boyut);
double alan_yuzdesi(const cv::Mat& maske);

cv::Mat catlak_bul(Ort::Session& model, const cv::Mat& resim, float esik);
