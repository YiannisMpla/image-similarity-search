#pragma once
#include <opencv2/features2d.hpp>
#include <vector>

//antistoixisi SIFT me kritirio Lowe
std::vector<cv::DMatch> lowematches(const cv::Mat& query,const cv::Mat& candidate,double rho);