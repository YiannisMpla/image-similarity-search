#include "kmeans.hpp"
#include <vector>
#include <numeric>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <iostream>

//epilogi K diaforetikon descriptors os arxika kentra
cv::Mat initcenters(const cv::Mat& descriptors,int K,std::mt19937& rng){
    if(K<=0 || descriptors.rows<K){
        throw std::runtime_error("Invalid number of centers");
    }

    std::vector<int> indices(descriptors.rows);
    std::iota(indices.begin(),indices.end(),0);
    std::shuffle(indices.begin(),indices.end(),rng);

    cv::Mat centers(K,descriptors.cols,descriptors.type());

    for(int i=0;i<K;i++){
        descriptors.row(indices[i]).copyTo(centers.row(i));
    }

    return centers;
}


//plisiestero kentro me eukleidia apostasi
int nearestcenter(const cv::Mat& descriptor,const cv::Mat& centers){
    if(descriptor.empty() || centers.empty() || descriptor.rows!=1 || descriptor.cols!=centers.cols ||
        descriptor.type()!=CV_32F || centers.type()!=CV_32F){
        throw std::runtime_error("Invalid descriptor or centers");
    }
    int nearest=0;
    double mindist=std::numeric_limits<double>::infinity();

    for(int i=0;i<centers.rows;i++){
        double dist=0.0;
        for(int d=0;d<descriptor.cols;d++){
            double dif=descriptor.at<float>(0,d)- centers.at<float>(i,d);
            dist+= dif*dif;
        }
        if(dist<mindist){
            mindist=dist;
            nearest=i;
        }
    }
    return nearest;
}

//vazoume kathe descriptor sto plisiestero kentro
std::vector<int> assignclusters(const cv::Mat& descriptors,const cv::Mat& centers){
    std::vector<int> assignments;
    assignments.reserve(descriptors.rows);

    //vriskoume to plisiestero kentro gia kathe descriptor
    for(int i=0;i<descriptors.rows;i++){
        int nearest=nearestcenter(descriptors.row(i),centers);
        assignments.push_back(nearest);
    }
    return assignments;
}


 //ypologismos neon kentron os mesoi oroi ton descriptors
cv::Mat updatecenters(const cv::Mat& descriptors,const cv::Mat& centers,const std::vector<int>& assignments){
    if(descriptors.empty() || centers.empty() ||
       descriptors.cols!=centers.cols ||
       descriptors.rows!=static_cast<int>(assignments.size()) ||
       descriptors.type()!=CV_32F || centers.type()!=CV_32F){
       throw std::runtime_error("Invalid data for center update");
    }

    //athroismata kai plithos descriptors ana systada
    std::vector<std::vector<double>> sums(
        centers.rows,std::vector<double>(centers.cols,0.0)
    );
    std::vector<int> counts(centers.rows,0);

    for(int i=0;i<descriptors.rows;i++){
        int j=assignments[i];

        if(j<0 || j>=centers.rows){
            throw std::runtime_error("Invalid cluster assignment");
        }

        counts[j]++;

        for(int d=0;d<descriptors.cols;d++){
            sums[j][d]+=descriptors.at<float>(i,d);
        }
    }

    //ypologismos mesou orou gia kathe kentro
    cv::Mat newcenters=centers.clone();

    for(int j=0;j<centers.rows;j++){
        if(counts[j]==0)
            continue;

        for(int d=0;d<centers.cols;d++){
            newcenters.at<float>(j,d)=sums[j][d]/counts[j];
        }
    }

    return newcenters;
}

//epanalipseis Lloyd mexri na statheropoiithoun oi anatheseis
cv::Mat kmeans(const cv::Mat& descriptors,int K,int maxiter,std::mt19937& rng){
    cv::Mat centers=initcenters(descriptors,K,rng);
    std::vector<int> previousa;

    for(int d=0;d<maxiter;d++){
        std::vector<int> assignments=assignclusters(descriptors,centers);
        int allagmena=0;

        if(previousa.empty()){
            allagmena=assignments.size();
        }
        else{
            for(int i=0;i<static_cast<int>(assignments.size());i++){
                if(assignments[i]!=previousa[i]){
                    allagmena++;
                }
            }
        }

        double allagi=static_cast<double>(allagmena)/descriptors.rows;
        std::cout<<"Iteration "<<d+1<<": "<<allagmena<<" changed assignments\n";

        //enimerosi kentron
        centers=updatecenters(descriptors,centers,assignments);
        previousa=assignments;

        //termatismos an oi allages einai mexri 1%
        if(allagi<=0.01){
            std::cout<<"K-means convergence criterion reached at iteration "<<d+1<<'\n';
            break;
        }
    }
    return centers;
}