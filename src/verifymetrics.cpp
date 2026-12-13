
#include "verifymetrics.hpp"
#include "metrics.hpp"
#include <cmath>
#include <stdexcept>

//ypologismos metrikon meta ton RANSAC
VerifyAfterSummary evaluateAfter(const std::vector<VerifyQueryResult>& before, const std::vector<VerifyTopCGeometryResult>& after,
    const std::vector<std::string>& imageids
){
    if(before.empty() || before.size()!=after.size()){
        throw std::invalid_argument("Invalid verification results");
    }

    VerifyAfterSummary summary;

    for(size_t i=0;i<before.size();i++){
        const auto& query=before[i];
        const auto& geometry=after[i];

        if(query.topC.size()!=geometry.ranked.size() || !std::isfinite(query.searchTimeMs) || !std::isfinite(geometry.verificationTimeMs) || query.searchTimeMs<0 ||
            geometry.verificationTimeMs<0){
            throw std::invalid_argument("Invalid geometric results");
        }

        std::vector<int> top10;
        std::vector<bool> seen(query.topC.size(),false);

        //elegxos oti den allaksan oi ipopsifioi
        for(const auto& candidate:geometry.ranked){
            int rank=candidate.initialRank-1;

            if(rank<0 || rank>=static_cast<int>(query.topC.size()) || seen[rank] || query.topC[rank]!=candidate.imageIndex || candidate.imageIndex<0 ||
               candidate.imageIndex>=static_cast<int>(imageids.size())){
                throw std::runtime_error("Invalid geometric ranking");
            }

            seen[rank]=true;

            //kratame tis 10 protes these
            if(top10.size()<10){
                top10.push_back(candidate.imageIndex);
            }
        }

        VerifyAfterScore score;
        score.recall5=recall(top10,imageids,query.sequence,5);
        score.recall10=recall(top10,imageids,query.sequence,10);
        score.ap10=averageprecision10(top10,imageids,query.sequence);

        summary.scores.push_back(score);
        summary.meanRecall5+=score.recall5;
        summary.meanRecall10+=score.recall10;
        summary.map10+=score.ap10;

        summary.averageVerificationTimeMs+=geometry.verificationTimeMs;
        summary.averageTotalTimeMs+=query.searchTimeMs+geometry.verificationTimeMs;
    }

    double n=static_cast<double>(before.size());

    summary.meanRecall5/=n;
    summary.meanRecall10/=n;
    summary.map10/=n;
    summary.averageVerificationTimeMs/=n;
    summary.averageTotalTimeMs/=n;

    return summary;
}
