#include "ivfpq.hpp"
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <utility>
#include <numeric>
#include <random>

//arxikopoiisi evretiriou IVFPQ
IVFPQsearch::IVFPQsearch(const cv::Mat& database,int kclusters,int nprobe,int M,int nbits,unsigned int seed)
    :data(database.clone()),kclusters(kclusters),nprobe(nprobe),M(M),nbits(nbits),seed(seed){

    //elegxos parametron
    if(data.empty() || data.type()!=CV_32F ||
       kclusters<0 || kclusters>data.rows ||
       nprobe<=0 || M<=0 || data.cols%M!=0 ||
       nbits<=0 || nbits>30 ||
       (1ULL<<nbits)>static_cast<unsigned long long>(data.rows)){
        throw std::invalid_argument("Invalid IVFPQ parameters");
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
        cv::TermCriteria(cv::TermCriteria::EPS+cv::TermCriteria::MAX_ITER,100,1e-4),
        1,cv::KMEANS_PP_CENTERS,centers);

    cv::theRNG().state=oldstate;

    //apothikeusi sustadon kai residuals
    clusters.resize(this->kclusters);
    assignments.resize(data.rows);
    cv::Mat residuals(data.rows,data.cols,CV_32F);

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

        assignments[i]=cluster;
        clusters[cluster].push_back(i);

        cv::Mat residual=data.row(i)-centers.row(cluster);
        residual.copyTo(residuals.row(i));
    }

    //elegxos plithous dianismaton
    int total=0;
    for(const auto& cluster:clusters){
        total+=static_cast<int>(cluster.size());
    }

    if(total!=data.rows){
        throw std::runtime_error("IVFPQ: missing database vectors");
    }

    //ekpaideusi PQ codebooks
    int subdim=data.cols/M;
    int codebooksize=1<<nbits;

    codebooks.resize(M);
    //kodikoi PQ gia kathe dianisma
    codes.resize(data.rows,std::vector<int>(M));

    auto pqstate=cv::theRNG().state;
    cv::theRNG().state=seed;

    for(int m=0;m<M;m++){
        int start=m*subdim;
        cv::Mat subdata=residuals.colRange(start,start+subdim).clone();
        cv::Mat sublabels;

        cv::kmeans(subdata,codebooksize,sublabels,
            cv::TermCriteria(cv::TermCriteria::EPS+cv::TermCriteria::MAX_ITER,100,1e-4),
            1,cv::KMEANS_PP_CENTERS,codebooks[m]);

        //apothikeusi kodikon apo to k-means
        for(int i=0;i<data.rows;i++){
            codes[i][m]=sublabels.at<int>(i,0);
        }
    }
    cv::theRNG().state=pqstate;
}

//anazitisi ipopsifion geitonon
std::vector<int> IVFPQsearch::candidates(const cv::Mat& query) const{
    if(query.rows!=1 || query.cols!=data.cols || query.type()!=CV_32F){
        throw std::invalid_argument("Invalid IVFPQ query");
    }

    //apostaseis apo ta kentra
    std::vector<std::pair<double,int>> distances;

    for(int i=0;i<kclusters;i++){
        double dist=cv::norm(query,centers.row(i),cv::NORM_L2);
        distances.push_back({dist,i});
    }

    std::sort(distances.begin(),distances.end());

    //epilogi kontinoteron sustadon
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

//proseggistiki apostasi me PQ codes
double IVFPQsearch::approxdist(const cv::Mat& query,int index) const{
    int cluster=assignments[index];
    int subdim=data.cols/M;
    double distance=0.0;

    for(int m=0;m<M;m++){
        int start=m*subdim;
        int code=codes[index][m];
        const float* q=query.ptr<float>()+start;
        const float* center=centers.ptr<float>(cluster)+start;
        const float* pq=codebooks[m].ptr<float>(code);

        for(int j=0;j<subdim;j++){
            float residual=q[j]-center[j];
            double diff=static_cast<double>(residual-pq[j]);
            distance+=diff*diff;
        }
    }

    return distance;
}

//anazitisi C kontinoteron geitonon
std::vector<int> IVFPQsearch::searchtopC(const cv::Mat& query,int C) const{
    if(C<=0){
        throw std::invalid_argument("Invalid number of candidates");
    }
    std::vector<int> possible=candidates(query);
    std::vector<std::pair<double,int>> distances;

    //LUT gia kathe epilegmeni sustada
    int subdim=data.cols/M;
    int codebooksize=1<<nbits;
    std::vector<std::vector<double>> lut(kclusters);

    for(int index:possible){
        int cluster=assignments[index];

        if(lut[cluster].empty()){
            lut[cluster].resize(M*codebooksize);

            for(int m=0;m<M;m++){
                int start=m*subdim;
                const float* q=query.ptr<float>()+start;
                const float* center=centers.ptr<float>(cluster)+start;

                for(int h=0;h<codebooksize;h++){
                    const float* pq=codebooks[m].ptr<float>(h);
                    double dist=0.0;

                    for(int j=0;j<subdim;j++){
                        float residual=q[j]-center[j];
                        double diff=static_cast<double>(residual-pq[j]);
                        dist+=diff*diff;
                    }

                    lut[cluster][m*codebooksize+h]=dist;
                }
            }
        }

        double dist=0.0;

        for(int m=0;m<M;m++){
            dist+=lut[cluster][m*codebooksize+codes[index][m]];
        }

        distances.push_back({dist,index});
    }

    std::sort(distances.begin(),distances.end());

    //epilogi top C
    std::vector<int> results;
    int count=std::min(C,static_cast<int>(distances.size()));
    for(int i=0;i<count;i++){
        results.push_back(distances[i].second);
    }

    return results;
}

//anazitisi 10 kontinoteron geitonon
std::vector<int> IVFPQsearch::searchtop10(const cv::Mat& query) const{
    return searchtopC(query,10);
}
