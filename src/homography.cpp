#include "homography.hpp"
#include <cmath>
#include <algorithm>

//kanonikopoiisi simeion
static bool normalizepoints(const std::vector<cv::Point2d>& points,std::vector<cv::Point2d>& normalized,cv::Mat& T){
    double cx=0.0,cy=0.0;

    for(const auto& p:points){
        if(!std::isfinite(p.x) || !std::isfinite(p.y)){
            return false;
        }
        cx+=p.x;
        cy+=p.y;
    }

    cx/=points.size();
    cy/=points.size();

    double mean=0.0;
    for(const auto& p:points){
        mean+=std::hypot(p.x-cx,p.y-cy);
    }
    mean/=points.size();

    if(mean<=1e-12 || !std::isfinite(mean)){
        return false;
    }

    double scale=std::sqrt(2.0)/mean;

    T=(cv::Mat_<double>(3,3)<<scale,0,-scale*cx, 0,scale,-scale*cy, 0,0,1);

    normalized.clear();
    for(const auto& p:points){
        normalized.emplace_back(scale*(p.x-cx),scale*(p.y-cy));
    }

    return true;
}

//elegxos ekfylismenon tetradon
static bool validfour(const std::vector<cv::Point2d>& points){
    for(int i=0;i<4;i++){
        for(int j=i+1;j<4;j++){
            cv::Point2d a=points[j]-points[i];

            if(a.dot(a)<1e-8){
                return false;
            }

            for(int k=j+1;k<4;k++){
                cv::Point2d b=points[k]-points[i];
                double area=a.x*b.y-a.y*b.x;

                if(std::abs(area)<1e-4){
                    return false;
                }
            }
        }
    }

    return true;
}

//ipologismos omografias me DLT kai SVD
bool normalizedDLT(const std::vector<cv::Point2d>& src,const std::vector<cv::Point2d>& dst,cv::Mat& H){
    H.release();

    if(src.size()!=dst.size() || src.size()<4){
        return false;
    }

    std::vector<cv::Point2d> a,b;
    cv::Mat Ta,Tb;

    if(!normalizepoints(src,a,Ta) || !normalizepoints(dst,b,Tb)){
        return false;
    }

    //elegxos 4 simion
    if(src.size()==4 && (!validfour(a) || !validfour(b))){
        return false;
    }

    //kataskevi pinaka A
    int n=static_cast<int>(src.size());
    cv::Mat A=cv::Mat::zeros(2*n,9,CV_64F);

    for(int i=0;i<n;i++){
        double x=a[i].x,y=a[i].y;
        double u=b[i].x,v=b[i].y;

        A.at<double>(2*i,0)=-x;
        A.at<double>(2*i,1)=-y;
        A.at<double>(2*i,2)=-1;
        A.at<double>(2*i,6)=u*x;
        A.at<double>(2*i,7)=u*y;
        A.at<double>(2*i,8)=u;

        A.at<double>(2*i+1,3)=-x;
        A.at<double>(2*i+1,4)=-y;
        A.at<double>(2*i+1,5)=-1;
        A.at<double>(2*i+1,6)=v*x;
        A.at<double>(2*i+1,7)=v*y;
        A.at<double>(2*i+1,8)=v;
    }

    //SVD: mikrotero deksi idiodianisma
    int flags=(src.size()==4)?cv::SVD::FULL_UV:0;
    cv::SVD svd(A,flags);

    if(svd.w.at<double>(7,0)<=
       1e-10*svd.w.at<double>(0,0)){
        return false;
    }

    cv::Mat Hn=svd.vt.row(8).reshape(1,3);

    //epanafora arxikon sintetagmenon
    cv::Mat result=Tb.inv()*Hn*Ta;

    if(!cv::checkRange(result)){
        return false;
    }

    double scale=result.at<double>(2,2);

    if(std::abs(scale)>1e-12){
        result/=scale;
    }
    else{
        scale=cv::norm(result);
        if(scale<=1e-12){
            return false;
        }
        result/=scale;
    }

    //elegxos arithmitikis antistrepsimotitas
    cv::SVD check(result,cv::SVD::NO_UV);

    if(check.w.at<double>(2,0)<=
       1e-10*check.w.at<double>(0,0)){
        return false;
    }

    cv::Mat inverse;
    if(cv::invert(result,inverse,cv::DECOMP_LU)==0 ||
       !cv::checkRange(inverse)){
        return false;
    }

    H=result;
    return true;
}
