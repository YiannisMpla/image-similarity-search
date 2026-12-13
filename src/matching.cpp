#include "matching.hpp"
#include <opencv2/core/utility.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>

//antistoixisi olon ton SIFT descriptors
std::vector<cv::DMatch> lowematches(const cv::Mat& query,const cv::Mat& candidate,double rho){
    if(!std::isfinite(rho) || rho<=0 || rho>=1){
        throw std::invalid_argument("Invalid Lowe ratio");
    }

    if((!query.empty() && (query.type()!=CV_32F || query.cols!=128)) ||
       (!candidate.empty() && (candidate.type()!=CV_32F || candidate.cols!=128))){
        throw std::invalid_argument("Invalid SIFT descriptors");
    }

    std::vector<cv::DMatch> matches;
    if(query.empty() || candidate.rows<2){
        return matches;
    }

    //xexoristo apotelesma gia kathe query descriptor
    std::vector<cv::DMatch> selected(query.rows);
    std::vector<unsigned char> accepted(query.rows,0);

    //parallili epexergasia query descriptors
    cv::parallel_for_(cv::Range(0,query.rows),[&](const cv::Range& range){
        for(int i=range.start;i<range.end;i++){
            double best1=std::numeric_limits<double>::infinity();
            double best2=std::numeric_limits<double>::infinity();
            int bestindex=-1;

            const float* q=query.ptr<float>(i);

            //2 kontinoteroi descriptors
            for(int j=0;j<candidate.rows;j++){
                const float* c=candidate.ptr<float>(j);
                double dist=0.0;

                //elegxos apostasis ana 16 stoixeia
                for(int k=0;k<128;k+=16){
                    for(int t=k;t<k+16;t++){
                        double diff=static_cast<double>(q[t])-c[t];
                        dist+=diff*diff;
                    }

                    if(dist>=best2){
                        break;
                    }
                }

                if(dist<best1){
                    best2=best1;
                    best1=dist;
                    bestindex=j;
                }
                else if(dist<best2){
                    best2=dist;
                }
            }

            //kritirio Lowe
            if(bestindex>=0 && best1<rho*rho*best2){
                selected[i]=cv::DMatch(i,bestindex,static_cast<float>(std::sqrt(best1)));
                accepted[i]=1;
            }
        }
    });

    //diatirisi arxikis seiras matches
    matches.reserve(query.rows);

    for(int i=0;i<query.rows;i++){
        if(accepted[i]){
            matches.push_back(selected[i]);
        }
    }

    return matches;
}
