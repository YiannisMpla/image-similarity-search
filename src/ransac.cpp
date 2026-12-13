#include "ransac.hpp"
#include "homography.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>

//sfalma epanaprovolis
static double reprojectionerror(const cv::Mat& H, const cv::Point2d& src,const cv::Point2d& dst){
    double x=src.x,y=src.y;

    double a=H.at<double>(0,0)*x+H.at<double>(0,1)*y+H.at<double>(0,2);
    double b=H.at<double>(1,0)*x+H.at<double>(1,1)*y+H.at<double>(1,2);
    double wx=H.at<double>(2,0)*x;
    double wy=H.at<double>(2,1)*y;
    double wz=H.at<double>(2,2);
    double z=wx+wy+wz;

    double magnitude=std::abs(wx)+std::abs(wy)+std::abs(wz);

    //elegxos paronomasti aneksartita apo tin klimaka
    double limit=1e-12*magnitude;

    if(!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(z) || !std::isfinite(magnitude) || std::abs(z)<=limit){
        return std::numeric_limits<double>::infinity();
    }

    double px=a/z,py=b/z;

    if(!std::isfinite(px) || !std::isfinite(py)){
        return std::numeric_limits<double>::infinity();
    }

    return std::hypot(px-dst.x,py-dst.y);
}

//ipologismos tis diamesou twn timwn (median)
static double median(std::vector<double> values){
    if(values.empty()){
        return std::numeric_limits<double>::infinity();
    }

    std::sort(values.begin(),values.end());
    int n=static_cast<int>(values.size());

    if(n%2==1){
        return values[n/2];
    }

    return values[n/2-1]/2.0+values[n/2]/2.0;
}

//ektimisi omografias me RANSAC
RansacResult runransac(const std::vector<cv::KeyPoint>& querypoints, const std::vector<cv::KeyPoint>& candidatepoints, const std::vector<cv::DMatch>& matches,
                       double tau,int Tmax,double p,bool adaptive,unsigned int seed){

    if(!std::isfinite(tau) || tau<=0 || Tmax<=0 || !std::isfinite(p) || p<=0 || p>=1){
        throw std::invalid_argument("Invalid RANSAC parameters");
    }

    RansacResult result;
    int M=static_cast<int>(matches.size());

    if(M<4){
        return result;
    }

    //syntetagmenes antistoixiseon
    std::vector<cv::Point2d> src,dst;

    for(const auto& match:matches){
        if(match.queryIdx<0 || match.queryIdx>=static_cast<int>(querypoints.size()) || match.trainIdx<0 || match.trainIdx>=static_cast<int>(candidatepoints.size())){
            throw std::invalid_argument("Invalid match indices");
        }

        const auto& a=querypoints[match.queryIdx].pt;
        const auto& b=candidatepoints[match.trainIdx].pt;

        src.emplace_back(a.x,a.y);
        dst.emplace_back(b.x,b.y);
    }

    //elegxos inliers kai median
    auto evaluate=[&](const cv::Mat& H){
        std::vector<int> indices;
        std::vector<double> errors;

        for(int i=0;i<M;i++){
            double error=reprojectionerror(H,src[i],dst[i]);

            if(error<tau){
                indices.push_back(i);
                errors.push_back(error);
            }
        }

        return std::make_pair(indices,median(errors));
    };

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> distribution(0,M-1);

    std::vector<int> bestindices;
    double bestmedian=std::numeric_limits<double>::infinity();

    int limit=Tmax;

    for(int t=0;t<limit;t++){
        result.iterations++;

        //epilogi 4 diaforetikon matches
        std::array<int,4> selected;

        for(int i=0;i<4;i++){
            int index;

            do{
                index=distribution(rng);
            }while(std::find(selected.begin(),selected.begin()+i,index)
                    !=selected.begin()+i);

            selected[i]=index;
        }

        std::vector<cv::Point2d> sampleSrc,sampleDst;

        for(int index:selected){
            sampleSrc.push_back(src[index]);
            sampleDst.push_back(dst[index]);
        }

        //DLT kai elegxos ekfylismenon tetradon
        cv::Mat H;

        if(!normalizedDLT(sampleSrc,sampleDst,H)){
            continue;
        }

        auto evaluation=evaluate(H);
        const auto& indices=evaluation.first;
        double error=evaluation.second;

        if(indices.size()<4){
            continue;
        }

        //epilogi kaliteris ypothesis
        if(indices.size()>bestindices.size() || (indices.size()==bestindices.size() && error<bestmedian)){

            bestindices=indices;
            bestmedian=error;

            //orio epanalipseon
            if(adaptive){
                double w=static_cast<double>(bestindices.size())/M;

                if(w>=1.0){
                    limit=t+1;
                }
                else if(w>0.0){
                    double estimate=std::ceil(
                        std::log1p(-p)/std::log1p(-std::pow(w,4))
                    );

                    if(std::isfinite(estimate) && estimate<limit){
                        limit=std::max(t+1,static_cast<int>(estimate));
                    }
                }
            }
        }
    }

    //apotyxia ean den vrethikan 4 inliers
    if(bestindices.size()<4){
        return result;
    }

    //refit mono apo ta inliers tis kaliteris ypothesis
    std::vector<cv::Point2d> refitSrc,refitDst;

    for(int index:bestindices){
        refitSrc.push_back(src[index]);
        refitDst.push_back(dst[index]);
    }

    cv::Mat refinedH;

    if(!normalizedDLT(refitSrc,refitDst,refinedH)){
        return result;
    }

    //telikos elegxos olon ton arxikon matches
    auto finalEvaluation=evaluate(refinedH);

    if(finalEvaluation.first.size()<4){
        return result;
    }

    result.H=refinedH;
    result.inliers=std::move(finalEvaluation.first);
    result.medianError=finalEvaluation.second;

    return result;
}
