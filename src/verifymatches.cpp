#include "verifymatches.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include "metrics.hpp"

//katataxi ipopsifion me vasi ta matches
std::vector<int> rankbymatches(const VerifyTopCGeometryResult& geometry){
    const auto& candidates=geometry.ranked;
    std::vector<int> order(candidates.size());
    std::iota(order.begin(),order.end(),0);

    //elegxos dedomenon
    std::vector<bool> seen(candidates.size(),false);

    for(const auto& candidate:candidates){
        int rank=candidate.initialRank-1;

        if(rank<0 || rank>=static_cast<int>(candidates.size()) || seen[rank] || candidate.imageIndex<0 || candidate.acceptedMatches<0){
            throw std::invalid_argument("Invalid matches ranking");
        }
        seen[rank]=true;
    }

    //perissotera matches proigountai
    std::sort(order.begin(),order.end(),[&](int a,int b){
        const auto& first=candidates[a];
        const auto& second=candidates[b];

        if(first.acceptedMatches!=second.acceptedMatches){
            return first.acceptedMatches>second.acceptedMatches;
        }

        return first.initialRank<second.initialRank;
    });

    std::vector<int> ranked;
    ranked.reserve(order.size());

    for(int index:order){
        ranked.push_back(candidates[index].imageIndex);
    }

    return ranked;
}


//metrikes katataxis Lowe matches
VerifyMatchesSummary evaluatematches(
    const std::vector<VerifyQueryResult>& before,
    const std::vector<VerifyTopCGeometryResult>& geometry,
    const std::vector<std::string>& imageids){

    if(before.empty() || before.size()!=geometry.size()){
        throw std::invalid_argument("Invalid matches results");
    }

    VerifyMatchesSummary summary;

    for(size_t i=0;i<before.size();i++){
        const auto& query=before[i];
        const auto& candidates=geometry[i].ranked;

        if(query.topC.size()!=candidates.size()){
            throw std::invalid_argument("Invalid Top C size");
        }

        //elegxos oti oi ipopsifioi den allaksan
        for(const auto& candidate:candidates){
            int rank=candidate.initialRank-1;

            if(rank<0 || rank>=static_cast<int>(query.topC.size()) || candidate.imageIndex<0 ||
               candidate.imageIndex>=static_cast<int>(imageids.size()) || query.topC[rank]!=candidate.imageIndex){
                throw std::invalid_argument("Invalid matches candidates");
            }
        }

        auto ranked=rankbymatches(geometry[i]);

        VerifyMatchesScore score;
        score.recall5=recall(ranked,imageids,query.sequence,5);
        score.recall10=recall(ranked,imageids,query.sequence,10);
        score.ap10=averageprecision10(ranked,imageids,query.sequence);

        summary.scores.push_back(score);
        summary.meanRecall5+=score.recall5;
        summary.meanRecall10+=score.recall10;
        summary.map10+=score.ap10;
    }

    double n=static_cast<double>(before.size());

    summary.meanRecall5/=n;
    summary.meanRecall10/=n;
    summary.map10/=n;

    return summary;
}

//emfanisi meson oron Lowe matches
void printmatchesSummary(std::ostream& out,const VerifyMatchesSummary& summary){
    out<<"MeanMatchesRecall@5: "<<summary.meanRecall5<<"\n";
    out<<"MeanMatchesRecall@10: "<<summary.meanRecall10<<"\n";
    out<<"MeanMatchesMAP@10: "<<summary.map10<<"\n";
}
