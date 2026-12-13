#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <map>

//evretirio LSH
class LSHsearch{
public:
    //dimiourgia LSH apo ti vasi
    LSHsearch(const cv::Mat& database,int k,int L,double w,unsigned int seed);

    //ipopsifioi geitones
    std::vector<int> candidates(const cv::Mat& query) const;

    //deka kontinoteroi geitones
    std::vector<int> searchtop10(const cv::Mat& query) const;

    //C kontinoteroi geitones
    std::vector<int> searchtopC(const cv::Mat& query,int C) const;

    private:
        //dedomena kai parametroi
        cv::Mat data;
        int k,L;
        double w;

        //tixaia dianismata provolis kai tixaies metatopiseis
        std::vector<cv::Mat> randomvectors;
        std::vector<std::vector<double>> shifts;

        //pinakes katakermatismou
        std::vector<std::map<std::vector<long long>,std::vector<int>>> hashtables;

        //ipologismos hash gia enan pinaka
        std::vector<long long> hashkey(const cv::Mat& point,int table) const;
};
