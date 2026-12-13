#include "ivfflat.hpp"
#include "exact.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <utility>
#include <numeric>
#include <random>

//arxikopoiisi evretiriou IVFFlat
IVFFlatsearch::IVFFlatsearch(const cv::Mat& database,int kclusters,int nprobe,unsigned int seed)
    :data(database.clone()),kclusters(kclusters),nprobe(nprobe),seed(seed){

    //elegxos parametron
    if(data.empty() || data.type()!=CV_32F || kclusters<0 || kclusters>data.rows || nprobe<=0){
        throw std::invalid_argument("Invalid IVFFlat parameters");
    }

    //megethos tyxaiou deigmatos
    int samplesize=static_cast<int>(std::ceil(std::sqrt(data.rows)));

    //plithos sustadon (default:12 apo validation set)
    if(this->kclusters==0){
        this->kclusters=std::min(12,samplesize-1);
    }

    if(this->kclusters>=samplesize){
        throw std::invalid_argument("kclusters must be smaller than training sample size");
    }

    //tixaio deigma gia k-means
    std::vector<int> indices(data.rows);
    std::iota(indices.begin(),indices.end(),0);
    std::mt19937 rng(seed);
    std::shuffle(indices.begin(),indices.end(),rng);
    cv::Mat sample(samplesize,data.cols,CV_32F);

    for(int i=0;i<samplesize;i++){
        data.row(indices[i]).copyTo(sample.row(i));
    }

    //omadopoiisi dianismaton me k-means
    cv::Mat labels;
    auto oldstate=cv::theRNG().state;
    cv::theRNG().state=seed;

    cv::kmeans(sample,this->kclusters,labels,
        cv::TermCriteria(cv::TermCriteria::EPS+cv::TermCriteria::MAX_ITER,100,1e-4), 1,cv::KMEANS_PP_CENTERS,centers);
    cv::theRNG().state=oldstate;

    //apothikeusi olon ton dianismaton stis sistades
    clusters.resize(this->kclusters);

    for(int i=0;i<data.rows;i++){
        int cluster=0;
        double best=cv::norm(data.row(i),centers.row(0),cv::NORM_L2SQR);

        for(int j=1;j<this->kclusters;j++){
            double dist=cv::norm(data.row(i),centers.row(j),cv::NORM_L2SQR);

            if(dist<best){
                best=dist;
                cluster=j;
            }
        }

        clusters[cluster].push_back(i);
    }

    //elegxos plithous dianismaton
    int total=0;
    for(const auto& cluster:clusters){
        total+=static_cast<int>(cluster.size());
    }

    if(total!=data.rows){
        throw std::runtime_error("IVFFlat: missing database vectors");
    }
}

//anazitisi ipopsifion geitonon
std::vector<int> IVFFlatsearch::candidates(const cv::Mat& query) const{
    if(query.rows!=1 || query.cols!=data.cols || query.type()!=CV_32F){
        throw std::invalid_argument("Invalid IVFFlat query");
    }

    //apostaseis apo ta kentra
    std::vector<std::pair<double,int>> distances;

    for(int i=0;i<kclusters;i++){
        double dist=cv::norm(query,centers.row(i),cv::NORM_L2);
        distances.push_back({dist,i});
    }

    std::sort(distances.begin(),distances.end());

    //epilogi kontinoteron sistadon
    std::vector<int> results;
    int count=std::min(nprobe,kclusters);

    for(int i=0;i<count;i++){
        int cluster=distances[i].second;
        for(int index:clusters[cluster]){
            results.push_back(index);
        }
    }

    return results;
}

//anazitisi C kontinoteron geitonon
std::vector<int> IVFFlatsearch::searchtopC(const cv::Mat& query,int C) const{
    if(C<=0){
        throw std::invalid_argument("Invalid number of candidates");
    }
    std::vector<int> possible=candidates(query);
    std::vector<std::pair<double,int>> distances;

    //ipologismos apostaseon
    for(int index:possible){
        double dist=euclidean(query,data.row(index));
        distances.push_back({dist,index});
    }

    //taxinomisi kata apostasi
    std::sort(distances.begin(),distances.end());

    std::vector<int> results;
    int count=std::min(C,static_cast<int>(distances.size()));

    for(int i=0;i<count;i++){
        results.push_back(distances[i].second);
    }

    return results;
}

//anazitisi 10 kontinoteron geitonon
std::vector<int> IVFFlatsearch::searchtop10(const cv::Mat& query) const{
    return searchtopC(query,10);
}
