#pragma once
#include "verifyargs.hpp"
#include "verifydata.hpp"
#include <opencv2/core.hpp>
#include <functional>
#include <string>
#include <vector>

//apotelesma enos query
struct VerifyQueryResult{
    std::string sequence;
    std::vector<int> topC;
    double searchTimeMs=0.0;
};

//koini diepafi anazitisis
using VerifySearch=std::function<std::vector<int>(const cv::Mat&)>;

VerifySearch createVerifySearch(const VerifyArgs& args,const cv::Mat& database);

std::vector<VerifyQueryResult> runVerifySearch(const VerifyArgs& args,const VerifyData& data);