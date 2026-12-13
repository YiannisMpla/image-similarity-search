#pragma once
#include <opencv2/core.hpp>
#include <vector>

//ipologismos omografias me normalized DLT
bool normalizedDLT(const std::vector<cv::Point2d>& src,const std::vector<cv::Point2d>& dst,cv::Mat& H);
