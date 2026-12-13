#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>

//apothikeusi kentron se arxeio
void savecenters(const cv::Mat& centers,const std::string& path);

//fortosi kentron apo arxeio
cv::Mat loadcenters(const std::string& path);

//apothikefsi dianysmaton vasis
void savedatabase(const cv::Mat& database,const std::vector<std::string>& imageids,const std::string& path);

//fortosi dianysmaton vasis
void loaddatabase(const std::string& path,cv::Mat& database,std::vector<std::string>& imageids);

//apothikeusi SIFT keypoints kai descriptors
void savesift(const std::vector<cv::KeyPoint>& keypoints,const cv::Mat& descriptors,const std::string& path);

//fortosi SIFT keypoints kai descriptors
void loadsift(const std::string& path,std::vector<cv::KeyPoint>& keypoints,cv::Mat& descriptors);
