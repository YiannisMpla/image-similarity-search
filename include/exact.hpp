#ifndef EXACT_HPP
#define EXACT_HPP
#include <opencv2/core.hpp>
#include <vector>

//efklidia apostasi
double euclidean(const cv::Mat& a,const cv::Mat& b);

std::vector<int> exactsearch(const cv::Mat& query,const cv::Mat& database,int C=10);

#endif