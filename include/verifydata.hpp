#pragma once
#include "verifyargs.hpp"
#include <opencv2/core.hpp>
#include <string>
#include <vector>

//dedomena gia tin anazitisi
struct VerifyData{
    cv::Mat centers;
    cv::Mat database;
    std::vector<std::string> imageids;
    std::vector<std::string> queries;
};

//fortosi dedomenon apo cache
VerifyData loadVerifyData(const VerifyArgs& args);