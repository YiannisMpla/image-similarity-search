#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <cstdint>

//evretirio IVFPQ
class IVFPQsearch{
public:
    IVFPQsearch(const cv::Mat& database,int kclusters,int nprobe,int M,int nbits,unsigned int seed);

    //ipopsifioi geitones
    std::vector<int> candidates(const cv::Mat& query) const;

    //anazitisi 10 kontinoteron geitonon
    std::vector<int> searchtop10(const cv::Mat& query) const;

    //anazitisi C kontinoteron geitonon
    std::vector<int> searchtopC(const cv::Mat& query,int C) const;

private:
    //dedomena kai parametroi
    cv::Mat data;
    int kclusters,nprobe,M,nbits;
    unsigned int seed;

    //kentra kai sustades
    cv::Mat centers;
    std::vector<std::vector<int>> clusters;
    //systada kathe dianismatos
    std::vector<int> assignments;

    //PQ codebooks kai kodikoi
    std::vector<cv::Mat> codebooks;
    std::vector<std::vector<int>> codes;

    double approxdist(const cv::Mat& query,int index) const;
};
