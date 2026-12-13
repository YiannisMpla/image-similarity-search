#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <random>
#include <vector>

cv::Mat sampleDescriptors(const cv::Mat& descriptors,int S,std::mt19937& rng);

//eksagogi SIFT keypoints kai descriptors
void extractSift(const std::string& path,std::vector<cv::KeyPoint>& keypoints,cv::Mat& descriptors);

//synartisi eksagogis SIFT
cv::Mat extractSift(const std::string& path);

//fortosi i eksagogi SIFT me cache
void extractSiftCached(const std::string& path,const std::string& cachepath,std::vector<cv::KeyPoint>& keypoints,cv::Mat& descriptors);
