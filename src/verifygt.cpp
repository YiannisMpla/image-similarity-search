#include "verifygt.hpp"
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <unordered_set>

//elegxos egkiris omografias
bool validHomography(const RansacResult& result){
    const cv::Mat& H=result.H;

    if(result.inliers.size()<4 || H.empty() || H.rows!=3 || H.cols!=3 || H.type()!=CV_64F || !cv::checkRange(H)){
        return false;
    }

    double scale=cv::norm(H,cv::NORM_INF);
    if(!std::isfinite(scale) || scale<=0){
        return false;
    }

    cv::Mat normalized=H/scale;
    cv::SVD svd(normalized,cv::SVD::NO_UV);

    double maximum=svd.w.at<double>(0);
    double minimum=svd.w.at<double>(2);

    return std::isfinite(maximum) && std::isfinite(minimum) && maximum>0 && minimum>maximum*1e-12;
}

//anagnosi ground truth omografias
static cv::Mat loadGT(const std::string& path){
    std::ifstream file(path);

    if(!file){
        throw std::runtime_error("Cannot open ground truth: "+path);
    }

    cv::Mat H(3,3,CV_64F);

    for(int r=0;r<3;r++){
        for(int c=0;c<3;c++){
            if(!(file>>H.at<double>(r,c))){
                throw std::runtime_error("Invalid ground truth: "+path);
            }
        }
    }

    if(!cv::checkRange(H)){
        throw std::runtime_error("Non-finite ground truth");
    }

    return H;
}

//provoli simeiou me omografia
static bool projectPoint(const cv::Mat& H,const cv::Point2d& p,cv::Point2d& projected){
    double x=H.at<double>(0,0)*p.x+H.at<double>(0,1)*p.y+H.at<double>(0,2);
    double y=H.at<double>(1,0)*p.x+H.at<double>(1,1)*p.y+H.at<double>(1,2);

    double wx=H.at<double>(2,0)*p.x;
    double wy=H.at<double>(2,1)*p.y;
    double wz=H.at<double>(2,2);
    double w=wx+wy+wz;
    double magnitude=std::abs(wx)+std::abs(wy)+std::abs(wz);

    //elegxos paronomasti aneksartita apo tin klimaka
    if(!std::isfinite(w) || !std::isfinite(magnitude) || std::abs(w)<=1e-12*magnitude){
        return false;
    }

    projected=cv::Point2d(x/w,y/w);

    return std::isfinite(projected.x) && std::isfinite(projected.y);
}

//elegxos provolis tessaron gonion
bool validHomography(const RansacResult& result,int width,int height){
    if(!validHomography(result) || width<=0 || height<=0){
        return false;
    }

    cv::Point2d corners[4]={
        {0,0},
        {static_cast<double>(width-1),0},
        {static_cast<double>(width-1),static_cast<double>(height-1)},
        {0,static_cast<double>(height-1)}
    };

    for(const auto& corner:corners){
        cv::Point2d projected;

        if(!projectPoint(result.H,corner,projected)){
            return false;
        }
    }

    return true;
}

//meso sfalma stis 4 gonies tis eikonas
static double cornerError(const cv::Mat& H,const cv::Mat& GT,int width,int height){
    cv::Point2d corners[4]={
        {0,0},
        {static_cast<double>(width-1),0},
        {static_cast<double>(width-1),static_cast<double>(height-1)},
        {0,static_cast<double>(height-1)}
    };

    double total=0.0;

    for(const auto& corner:corners){
        cv::Point2d estimated,actual;

        if(!projectPoint(H,corner,estimated) || !projectPoint(GT,corner,actual)){
            return std::numeric_limits<double>::quiet_NaN();
        }

        total+=cv::norm(estimated-actual);
    }

    return total/4.0;
}

//axiologisi sxetikon zevgon HPatches
VerifyGTSummary evaluateGroundTruth(const VerifyArgs& args,const VerifyData& data,
    const std::vector<VerifyQueryResult>& before,const std::vector<VerifyTopCGeometryResult>& after){

    if(before.empty() || before.size()!=after.size()){
        throw std::invalid_argument("Invalid ground truth results");
    }

    //elegxos plithous kai seiras queries
    if(before.size()!=data.queries.size()){
        throw std::invalid_argument("Invalid number of queries");
    }

    for(size_t i=0;i<before.size();i++){
        if(before[i].sequence!=data.queries[i]){
            throw std::invalid_argument("Invalid query sequence");
        }
    }

    VerifyGTSummary summary;
    summary.totalPairs=static_cast<int>(before.size())*5;

    double totalError=0.0;

    for(size_t i=0;i<before.size();i++){
        const auto& query=before[i];
        const auto& geometry=after[i];

        if(query.topC.size()!=geometry.ranked.size()){
            throw std::runtime_error("Invalid Top C geometry");
        }

        cv::Mat image;
        std::unordered_set<int> seen;

        for(const auto& candidate:geometry.ranked){
            int index=candidate.imageIndex;
            int rank=candidate.initialRank-1;

            if(index<0 || index>=static_cast<int>(data.imageids.size()) || rank<0 || rank>=static_cast<int>(query.topC.size()) ||
               query.topC[rank]!=index || !seen.insert(index).second){
                throw std::runtime_error("Invalid candidate");
            }

            const std::string& id=data.imageids[index];

            //mono sxetikes eikones I2-I6
            for(int j=2;j<=6;j++){
                if(id!=query.sequence+"/"+std::to_string(j)){
                    continue;
                }

                //diastaseis arxikis eikonas
                if(image.empty()){
                    std::string path=args.hp+"/"+query.sequence+"/1.ppm";
                    image=cv::imread(path,cv::IMREAD_GRAYSCALE);

                    if(image.empty()){
                        throw std::runtime_error("Cannot read query image");
                    }
                }

                if(!validHomography(candidate.ransac,image.cols,image.rows)){
                    break;
                }

                //ground truth H_1_j
                std::string gtpath=args.hp+"/"+query.sequence+
                    "/H_1_"+std::to_string(j);

                cv::Mat GT=loadGT(gtpath);

                double error=cornerError(
                    candidate.ransac.H,GT,image.cols,image.rows
                );

                if(!std::isfinite(error)){
                    break;
                }

                summary.validPairs++;
                totalError+=error;

                if(error<5.0){
                    summary.accuratePairs++;
                }

                break;
            }
        }
    }

    double denominator=static_cast<double>(summary.totalPairs);

    summary.validHomographyRate=summary.validPairs/denominator;
    summary.accurateHomographyRate5px=summary.accuratePairs/denominator;

    if(summary.validPairs>0){
        summary.meanCornerErrorPx=totalError/summary.validPairs;
    }

    return summary;
}
