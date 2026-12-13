#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <unordered_map>
#include <cstdint>

//evretirio hypercube
class HypercubeSearch{
public:
    //dimiourgia hypercube apo ti vasi
    HypercubeSearch(const cv::Mat& database,int kproj,double w,int probes,int M,unsigned int seed);

    //ipopsifioi geitones
    std::vector<int> candidates(const cv::Mat& query) const;

    //10 kontinoteroi geitones
    std::vector<int> searchtop10(const cv::Mat& query) const;

    //C kontinoteroi geitones
    std::vector<int> searchtopC(const cv::Mat& query,int C) const;

    private:
        //dedomena kai parametroi
        cv::Mat data;
        int kproj,probes,M;
        double w;
        unsigned int seed;

        //tixaies provoles kai metatopiseis
        cv::Mat randomvectors;
        std::vector<double> shifts;

        //korifes tou hypercube
        std::unordered_map<std::uint64_t,std::vector<int>> vertices;

        //ipologismos korifis dianismatos
        std::uint64_t vertex(const cv::Mat& point) const;
};
