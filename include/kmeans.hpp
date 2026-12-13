#pragma once
#include <opencv2/core.hpp>
#include <random>
#include <vector>

//tyxaia arxikopoiisi K kentron
cv::Mat initcenters(const cv::Mat& descriptors,int K,std::mt19937& rng);

//gia na vroume to plisiestero kentro
int nearestcenter(const cv::Mat& descriptor,const cv::Mat& centers);

//vazoume kathe descriptor sto plisiestero kentro
std::vector<int> assignclusters(const cv::Mat& descriptors,const cv::Mat& centers);

//epanypolgismos kentron
cv::Mat updatecenters(const cv::Mat& descriptors,const cv::Mat& centers,const std::vector<int>& assignments);

//epanaliptikos algorithmos Lloyd(vasi diafanion)
cv::Mat kmeans(const cv::Mat& descriptors,int K,int maxiter,std::mt19937& rng);
