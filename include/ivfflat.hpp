#pragma once
#include <opencv2/core.hpp>
#include <vector>

//evretirio IVFFlat
class IVFFlatsearch{
public:
    //dimiourgia evretiriou
    IVFFlatsearch(const cv::Mat& database,int kclusters,int nprobe,unsigned int seed);

    //ipopsifioi geitones
    std::vector<int> candidates(const cv::Mat& query) const;

    //10 kontinoteroi geitones
    std::vector<int> searchtop10(const cv::Mat& query) const;

    //C kontinoteroi geitones
    std::vector<int> searchtopC(const cv::Mat& query,int C) const;

private:
    //dedomena kai parametroi
    cv::Mat data;
    int kclusters,nprobe;
    unsigned int seed;

    //kentra kai sustades
    cv::Mat centers;
    std::vector<std::vector<int>> clusters;
};
