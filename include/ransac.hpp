#pragma once
#include <opencv2/features2d.hpp>
#include <vector>
#include <limits>

//apotelesma RANSAC
struct RansacResult{
    cv::Mat H;
    std::vector<int> inliers;
    double medianError=std::numeric_limits<double>::infinity();
    int iterations=0;
};

//ektimisi omografias me RANSAC
RansacResult runransac(const std::vector<cv::KeyPoint>& querypoints, const std::vector<cv::KeyPoint>& candidatepoints, const std::vector<cv::DMatch>& matches,
                       double tau,int Tmax,double p,bool adaptive,unsigned int seed);
