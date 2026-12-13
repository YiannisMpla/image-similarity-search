#pragma once
#include "verifyargs.hpp"
#include "ransac.hpp"
#include "verifysearch.hpp"
#include "verifydata.hpp"
#include <opencv2/features2d.hpp>
#include <vector>
#include <string>

//apotelesma geometrikis epalithefsis
struct VerifyPairResult{
    int acceptedMatches=0;
    RansacResult ransac;
};

VerifyPairResult verifyPair(const std::vector<cv::KeyPoint>& querykeys, const cv::Mat& querydesc, const std::vector<cv::KeyPoint>& candidatekeys,
    const cv::Mat& candidatedesc, const VerifyArgs& args, unsigned int seed
);

//pliri SIFT dedomena eikonas
struct VerifyImageFeatures{
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
};

//apotelesma epalithefsis ipopsifias eikonas
struct VerifyGeometryCandidate{
    int imageIndex=-1;
    int initialRank=0;
    int acceptedMatches=0;
    RansacResult ransac;
};

//aporripsi mi egkiron omografion
void rejectInvalidHomographies(std::vector<VerifyGeometryCandidate>& candidates, int width,int height);

//teliko apotelesma Top C
struct VerifyTopCGeometryResult{
    std::vector<VerifyGeometryCandidate> ranked;
    double verificationTimeMs=0.0;
};

VerifyTopCGeometryResult verifyTopCFeatures(const VerifyImageFeatures& query, const std::vector<int>& topC, const std::vector<VerifyImageFeatures>& candidates,
    const VerifyArgs& args,unsigned int seed,cv::Size querySize=cv::Size());

//metatropi image ID se diadromi arxeiou
std::string verifyImagePath(const VerifyArgs& args,const std::string& imageid);

//fortosi pliron SIFT keypoints kai descriptors apo cache
VerifyImageFeatures loadVerifyImageFeatures(const std::string& path,const std::string& cachepath);

//geometriki epalithefsi olon ton Top C enos query
VerifyTopCGeometryResult verifyQueryGeometry(const VerifyArgs& args,const VerifyData& data,const VerifyQueryResult& query);
