//bag of visual words implementation
#include "bovw.hpp"
#include "kmeans.hpp"
#include <stdexcept>

//kataskevi kanonikopoiimenou dianysmatos
cv::Mat buildbow(const cv::Mat& descriptors,const cv::Mat& centers){
    if(centers.empty() || centers.type()!=CV_32F){
        throw std::runtime_error("Invalid centers");
    }

    cv::Mat imgvec=cv::Mat::zeros(1,centers.rows,CV_32F);

    if(descriptors.empty()){
        return imgvec;
    }

    if(descriptors.type()!=CV_32F || descriptors.cols!=centers.cols){
        throw std::runtime_error("Invalid descriptors");
    }

    //anathesi kathe descriptor sto plisiestero kentro
    for(int idx=0;idx<descriptors.rows;idx++){
        int cluster=nearestcenter(descriptors.row(idx),centers);
        imgvec.at<float>(0,cluster)++;
    }

    //kanonikopoiisi me to plithos descriptors
    for(int center=0;center<centers.rows;center++){
        imgvec.at<float>(0,center)/=descriptors.rows;
    }

    return imgvec;
}
