#include "hypercube.hpp"
#include <random>
#include <stdexcept>
#include <cmath>
#include <queue>
#include <unordered_set>
#include "exact.hpp"
#include <algorithm>
#include <utility>

//arxikopoiisi evretiriou hypercube
HypercubeSearch::HypercubeSearch(const cv::Mat& database,int kproj,double w,int probes,int M,unsigned int seed)
    :data(database.clone()),kproj(kproj),probes(probes),M(M),w(w),seed(seed){

    //elegxos parametron
    if(data.empty() || data.type()!=CV_32F ||
       kproj<=0 || kproj>63 || probes<=0 || M<=0 ||
       !std::isfinite(w) || w<=0){
        throw std::invalid_argument("Invalid Hypercube parameters");
    }

    //dimiourgia tixaion provolon
    std::mt19937 generator(seed);
    std::normal_distribution<float> normal(0.0f,1.0f);
    std::uniform_real_distribution<double> uniform(0.0,w);

    randomvectors=cv::Mat(kproj,data.cols,CV_32F);
    shifts.resize(kproj);

    for(int i=0;i<kproj;i++){
        for(int j=0;j<data.cols;j++){
            randomvectors.at<float>(i,j)=normal(generator);
        }
        shifts[i]=uniform(generator);
    }

    //topothetisi dianismaton stis korifes
    for(int i=0;i<data.rows;i++){
        std::uint64_t code=vertex(data.row(i));
        vertices[code].push_back(i);
    }
}

//ipologismos korifis hypercube
std::uint64_t HypercubeSearch::vertex(const cv::Mat& point) const{
    if(point.rows!=1 || point.cols!=data.cols || point.type()!=CV_32F){
        throw std::invalid_argument("Invalid Hypercube vector");
    }

    std::uint64_t code=0;
    const float* values=point.ptr<float>(0);

    for(int i=0;i<kproj;i++){
        const float* projection=randomvectors.ptr<float>(i);
        double dot=0.0;

        for(int j=0;j<data.cols;j++){
            dot+=static_cast<double>(values[j])*projection[j];
        }

        long long h=static_cast<long long>(std::floor((dot+shifts[i])/w));

        //statheri tixaia antistoixisi hash se bit
        std::uint64_t key=static_cast<std::uint64_t>(h);
        std::seed_seq init{
            seed,static_cast<unsigned int>(i),
            static_cast<unsigned int>(key),
            static_cast<unsigned int>(key>>32)
        };

        std::mt19937 generator(init);
        std::uniform_int_distribution<int> binary(0,1);

        if(binary(generator)==1){
            code|=(std::uint64_t{1}<<i);
        }
    }

    return code;
}

//anazitisi ipopsifion geitonon
std::vector<int> HypercubeSearch::candidates(const cv::Mat& query) const{
    std::vector<int> results;
    std::queue<std::uint64_t> pending;
    std::unordered_set<std::uint64_t> visited;

    std::uint64_t start=vertex(query);
    pending.push(start);
    visited.insert(start);

    int checked=0;

    while(!pending.empty() && checked<probes &&
          static_cast<int>(results.size())<M){

        std::uint64_t code=pending.front();
        pending.pop();
        checked++;

        //elegxos dianismaton korifis
        auto it=vertices.find(code);

        if(it!=vertices.end()){
            for(int index:it->second){
                if(static_cast<int>(results.size())>=M){
                    break;
                }
                results.push_back(index);
            }
        }

        //geitonikes korifes
        for(int i=0;i<kproj;i++){
            std::uint64_t neighbor=code^(std::uint64_t{1}<<i);

            if(visited.insert(neighbor).second){
                pending.push(neighbor);
            }
        }
    }

    return results;
}

//C kontinoteroi ipopsifioi geitones
std::vector<int> HypercubeSearch::searchtopC(const cv::Mat& query,int C) const{
    if(C<=0){
        throw std::invalid_argument("Invalid number of candidates");
    }

    std::vector<int> possible=candidates(query); //anazitisi ipopsifion
    std::vector<std::pair<double,int>> distances;

    for(int index:possible){ //apostasis
        double dist=euclidean(query,data.row(index));
        distances.push_back({dist,index});
    }

    std::sort(distances.begin(),distances.end()); //taxinomisi ana apostasi
    std::vector<int> results;
    int count=std::min(C,static_cast<int>(distances.size()));

    for(int i=0;i<count;i++){
        results.push_back(distances[i].second);
    }
    return results;
}

//10 kontinoteroi ipopsifioi geitones
std::vector<int> HypercubeSearch::searchtop10(const cv::Mat& query) const{
    return searchtopC(query,10);
}
