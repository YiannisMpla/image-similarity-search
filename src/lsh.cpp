#include "lsh.hpp"
#include <random>
#include <stdexcept>
#include <cmath>
#include "exact.hpp"
#include <algorithm>
#include <utility>

//arxikopoiisi evretiriou LSH
LSHsearch::LSHsearch(const cv::Mat& database,int k,int L,double w,unsigned int seed) :data(database.clone()),k(k),L(L),w(w){
    if(data.empty() || data.type()!=CV_32F || k<=0 || L<=0 || w<=0){
        throw std::invalid_argument("Invalid LSH parameters");
    }

    //gennitria tixaion arithmon
    std::mt19937 generator(seed);
    std::normal_distribution<double> normal(0.0,1.0);
    std::uniform_real_distribution<double> uniform(0.0,w);

    //dimiourgia provolon kai metatopiseon
    for(int i=0;i<L;i++){
        cv::Mat vectors(k,data.cols,CV_32F);
        std::vector<double> tableshifts(k);

        for(int j=0;j<k;j++){
            for(int d=0;d<data.cols;d++){
                vectors.at<float>(j,d)=static_cast<float>(normal(generator));
            }
            tableshifts[j]=uniform(generator);
        }

        randomvectors.push_back(vectors);
        shifts.push_back(tableshifts);
    }

    //eisagogi dianismaton stous pinakes
    hashtables.resize(L);

    for(int i=0;i<L;i++){
        for(int j=0;j<data.rows;j++){
            std::vector<long long> key=hashkey(data.row(j),i);
            hashtables[i][key].push_back(j);
        }
    }
}

//ipologismos k hash timon
std::vector<long long> LSHsearch::hashkey(const cv::Mat& point,int table) const{
    std::vector<long long> key;
    const float* values=point.ptr<float>(0);

    for(int j=0;j<k;j++){
        const float* randomvector=randomvectors[table].ptr<float>(j);
        double dot=0.0;

        for(int d=0;d<data.cols;d++){
            dot+=static_cast<double>(values[d])*randomvector[d];
        }

        long long h=static_cast<long long>(std::floor((dot+shifts[table][j])/w));
        key.push_back(h);
    }

    return key;
}

//evresi monadikon ipopsifion geitonon
std::vector<int> LSHsearch::candidates(const cv::Mat& query) const{
    if(query.rows!=1 || query.cols!=data.cols || query.type()!=CV_32F){
        throw std::invalid_argument("Invalid query vector");
    }

    std::vector<int> results;
    std::vector<bool> visited(data.rows,false);

    for(int i=0;i<L;i++){
        std::vector<long long> key=hashkey(query,i);
        auto it=hashtables[i].find(key);

        if(it!=hashtables[i].end()){
            for(int index:it->second){
                if(!visited[index]){
                    visited[index]=true;
                    results.push_back(index);
                }
            }
        }
    }
    return results;
}

//anazitisi C kontinoteron geitonon apo candidates
std::vector<int> LSHsearch::searchtopC(const cv::Mat& query,int C) const{
    if(C<=0){
        throw std::invalid_argument("Invalid number of candidates");
    }

    std::vector<int> possible=candidates(query);
    std::vector<std::pair<double,int>> distances;

    //ipologismos apostaseon twn candidates
    for(int index:possible){
        double dist=euclidean(query,data.row(index));
        distances.push_back({dist,index});
    }

    //taksinomisi me afksousa apostasi
    std::sort(distances.begin(),distances.end());

    std::vector<int> results;
    int count=std::min(C,static_cast<int>(distances.size()));

    for(int i=0;i<count;i++){
        results.push_back(distances[i].second);
    }

    return results;
}

//anazitisi deka kontinoteron geitonon
std::vector<int> LSHsearch::searchtop10(const cv::Mat& query) const{
    return searchtopC(query,10);
}
