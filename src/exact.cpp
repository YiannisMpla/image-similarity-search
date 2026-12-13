#include "exact.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <utility>
#include <vector>

//ipologismos efklidias apostasis
double euclidean(const cv::Mat& a,const cv::Mat& b){
    if(a.rows!=1 || b.rows!=1 ||
       a.cols!=b.cols ||
       a.type()!=CV_32F || b.type()!=CV_32F){
        throw std::runtime_error("Invalid vectors for distance");
    }
    double sum=0.0;

    for(int i=0;i<a.cols;i++){
        double diff=static_cast<double>(a.at<float>(0,i))-b.at<float>(0,i);
        sum+=diff*diff;
    }

    return std::sqrt(sum);
}

//exantlitiki anazitisi C kontinoteron eikonon
std::vector<int> exactsearch(const cv::Mat& query,const cv::Mat& database,int C){
    if(database.empty() || database.type()!=CV_32F || query.rows!=1 || 
        query.cols!=database.cols || query.type()!=CV_32F){
            throw std::runtime_error("Invalid exact search input");
    }

    if(C<=0){
        throw std::runtime_error("Invalid number of candidates");
    }

    std::vector<std::pair<double,int>> distances;

    for(int i=0;i<database.rows;i++){
        double dist=euclidean(query,database.row(i));
        distances.push_back({dist,i});
    }

    std::sort(distances.begin(),distances.end());

    std::vector<int> apotelesmata;
    int count=std::min(C,static_cast<int>(distances.size()));

    for(int i=0;i<count;i++){
        apotelesmata.push_back(distances[i].second);
    }

    return apotelesmata;
}
