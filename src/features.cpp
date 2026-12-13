#include "features.hpp"
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include "saved.hpp"
#include <filesystem>

//anagnosi eikonas kai eksagogi SIFT
void extractSift(const std::string& path,std::vector<cv::KeyPoint>& keypoints,cv::Mat& descriptors){
    cv::Mat gray=cv::imread(path,cv::IMREAD_GRAYSCALE);

    if(gray.empty()){
        throw std::runtime_error("Cannot open image");
    }
    auto sift=cv::SIFT::create();
    sift->detectAndCompute(gray,cv::noArray(),keypoints,descriptors);
}

//eksagogi mono SIFT descriptors
cv::Mat extractSift(const std::string& path){
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    extractSift(path,keypoints,descriptors);
    return descriptors;
}

//tixaia epilogi mexri S descriptors xoris epanalipsi
cv::Mat sampleDescriptors(const cv::Mat& descriptors,int S,std::mt19937& rng){
    std::vector<int> indices(descriptors.rows);
    std::iota(indices.begin(),indices.end(),0);
    std::shuffle(indices.begin(),indices.end(),rng);

    cv::Mat selected;
    int plithos=std::min(S,descriptors.rows);

    for(int i=0;i<plithos;i++){
        selected.push_back(descriptors.row(indices[i]));
    }
    return selected;
}

//fortosi i eksagogi SIFT me cache
void extractSiftCached(const std::string& path,const std::string& cachepath,std::vector<cv::KeyPoint>& keypoints,cv::Mat& descriptors){
    namespace fs=std::filesystem;

    //elegxos an to cache einai enimeromeno
    if(fs::exists(cachepath) && fs::last_write_time(cachepath)>=fs::last_write_time(path)){
        try{
            loadsift(cachepath,keypoints,descriptors);
            return;
        }
        catch(const std::exception&){
            //an to cache einai lathos, ipologismos apo tin arxi
        }
    }

    //eksagogi olon ton SIFT
    extractSift(path,keypoints,descriptors);

    //dimiourgia fakelou cache
    fs::path parent=fs::path(cachepath).parent_path();
    if(!parent.empty()){
        fs::create_directories(parent);
    }

    savesift(keypoints,descriptors,cachepath);
}
