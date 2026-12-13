#include "verifyoutput.hpp"
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

//teliko arxeio apotelesmaton
void saveVerificationResults(
    const std::string& path,
    const VerifyArgs& args,
    const std::vector<VerifyQueryResult>& results,
    const std::vector<std::string>& imageids,
    const VerifyInitialSummary& initial,
    const std::vector<VerifyTopCGeometryResult>& geometryResults,
    const VerifyAfterSummary& after,
    const VerifyGTSummary& gt
){
    if(results.empty() ||
       results.size()!=geometryResults.size() ||
       results.size()!=initial.scores.size() ||
       results.size()!=after.scores.size() ||
       gt.totalPairs!=static_cast<int>(results.size())*5){
        throw std::invalid_argument("Invalid verification output data");
    }

    std::ofstream out(path);
    if(!out){
        throw std::runtime_error("Cannot open output: "+path);
    }

    out<<std::setprecision(12);
    out<<args.method<<"\n";

    for(size_t i=0;i<results.size();i++){
        const auto& query=results[i];
        const auto& geometry=geometryResults[i];
        const auto& beforeScore=initial.scores[i];
        const auto& afterScore=after.scores[i];

        if(query.topC.size()!=geometry.ranked.size()){
            throw std::runtime_error("Invalid Top C output");
        }

        //diastaseis eikonas query
        std::string querypath=args.hp+"/"+query.sequence+"/1.ppm";
        cv::Mat queryimage=cv::imread(querypath,cv::IMREAD_GRAYSCALE);

        if(queryimage.empty()){
            throw std::runtime_error("Cannot read query image");
        }

        out<<"Query: "<<query.sequence<<"\n";
        out<<"Candidates: "<<query.topC.size()<<"\n";

        //arxiki katataxi
        size_t count=std::min<size_t>(10,query.topC.size());

        for(size_t j=0;j<query.topC.size();j++){
            int index=query.topC[j];

            if(index<0 || index>=static_cast<int>(imageids.size())){
                throw std::runtime_error("Invalid image index");
            }

            if(j<count){
                out<<"Before-Rank-"<<j+1<<": "<<imageids[index]<<"\n";
            }
        }

        //teliki katataxi
        std::vector<bool> seen(query.topC.size(),false);

        for(size_t j=0;j<geometry.ranked.size();j++){
            const auto& candidate=geometry.ranked[j];
            int rank=candidate.initialRank-1;
            int index=candidate.imageIndex;

            if(rank<0 || rank>=static_cast<int>(query.topC.size()) ||
               index<0 || index>=static_cast<int>(imageids.size()) ||
               seen[rank] || query.topC[rank]!=index){
                throw std::runtime_error("Invalid geometric ranking");
            }

            seen[rank]=true;

            if(j>=10){
                continue;
            }

            bool valid=validHomography(candidate.ransac,queryimage.cols,queryimage.rows);

            out<<"After-Rank-"<<j+1<<": "<<imageids[index]<<"\n";
            out<<"After-Inliers-"<<j+1<<": "
               <<(valid ? candidate.ransac.inliers.size() : 0)<<"\n";

            out<<"After-MedianError-"<<j+1<<": ";

            if(valid){
                if(!std::isfinite(candidate.ransac.medianError)){
                    throw std::runtime_error("Invalid median error");
                }
                out<<candidate.ransac.medianError<<"\n";
            }
            else{
                out<<"NA\n";
            }
        }

        //metrices ana query
        out<<"Before-Recall@5: "<<beforeScore.recall5<<"\n";
        out<<"Before-Recall@10: "<<beforeScore.recall10<<"\n";
        out<<"Before-AP@10: "<<beforeScore.ap10<<"\n";

        out<<"After-Recall@5: "<<afterScore.recall5<<"\n";
        out<<"After-Recall@10: "<<afterScore.recall10<<"\n";
        out<<"After-AP@10: "<<afterScore.ap10<<"\n";
        out<<"\n";
    }

    //meses metrices
    out<<"MeanBeforeRecall@5: "<<initial.meanRecall5<<"\n";
    out<<"MeanBeforeRecall@10: "<<initial.meanRecall10<<"\n";
    out<<"MeanBeforeMAP@10: "<<initial.map10<<"\n";

    out<<"MeanAfterRecall@5: "<<after.meanRecall5<<"\n";
    out<<"MeanAfterRecall@10: "<<after.meanRecall10<<"\n";
    out<<"MeanAfterMAP@10: "<<after.map10<<"\n";

    //xronoi
    out<<"AverageCandidateTimeMs: "<<initial.averageSearchMs<<"\n";
    out<<"AverageVerificationTimeMs: "<<after.averageVerificationTimeMs<<"\n";
    out<<"AverageTotalTimeMs: "<<after.averageTotalTimeMs<<"\n";

    //axiologisi omografion
    out<<"ValidHomographyRate: "<<gt.validHomographyRate<<"\n";
    out<<"AccurateHomographyRate5px: "<<gt.accurateHomographyRate5px<<"\n";

    out<<"MeanCornerErrorPx: ";

    if(gt.validPairs==0){
        out<<"NA\n";
    }
    else{
        if(!std::isfinite(gt.meanCornerErrorPx)){
            throw std::runtime_error("Invalid mean corner error");
        }
        out<<gt.meanCornerErrorPx<<"\n";
    }

    if(!out){
        throw std::runtime_error("Cannot write verification output");
    }
}
