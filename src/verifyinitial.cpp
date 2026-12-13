#include "verifyinitial.hpp"
#include "metrics.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <stdexcept>

//ypologismos arxikon metrikon
VerifyInitialSummary evaluateInitial(
    const std::vector<VerifyQueryResult>& results,
    const std::vector<std::string>& imageids){

    if(results.empty()){
        throw std::invalid_argument("No query results");
    }

    VerifyInitialSummary summary;

    for(const auto& result:results){
        //kratame mono tis 10 protes eikones
        int count=std::min(10,static_cast<int>(result.topC.size()));

        std::vector<int> top10(
            result.topC.begin(),
            result.topC.begin()+count
        );

        VerifyInitialScore score;
        score.recall5=recall(top10,imageids,result.sequence,5);
        score.recall10=recall(top10,imageids,result.sequence,10);
        score.ap10=averageprecision10(top10,imageids,result.sequence);

        summary.scores.push_back(score);
        summary.meanRecall5+=score.recall5;
        summary.meanRecall10+=score.recall10;
        summary.map10+=score.ap10;
        summary.averageSearchMs+=result.searchTimeMs;
    }

    double n=static_cast<double>(results.size());

    summary.meanRecall5/=n;
    summary.meanRecall10/=n;
    summary.map10/=n;
    summary.averageSearchMs/=n;

    return summary;
}

//apothikeusi arxikon apotelesmaton
void saveInitialResults(
    const std::string& path,
    const VerifyArgs& args,
    const std::vector<VerifyQueryResult>& results,
    const std::vector<std::string>& imageids,
    const VerifyInitialSummary& summary){

    if(results.size()!=summary.scores.size()){
        throw std::invalid_argument("Invalid initial summary");
    }

    std::ofstream file(path);

    if(!file){
        throw std::runtime_error("Cannot open output file");
    }

    file<<std::setprecision(9);

    //onoma methodou
    std::string method=args.method;
    if(method=="exact") method="Exact Search";
    else if(method=="lsh") method="LSH";
    else if(method=="hypercube") method="Hypercube";
    else if(method=="ivfflat") method="IVFFlat";
    else if(method=="ivfpq") method="IVFPQ";
    file<<method<<"\n";

    int fewerthanC=0;
    for(size_t i=0;i<results.size();i++){
        const auto& result=results[i];
        if(static_cast<int>(result.topC.size())<args.C){
            fewerthanC++;
        }
        const auto& score=summary.scores[i];

        file<<"Query: "<<result.sequence<<"\n";
        file<<"Candidates: "<<result.topC.size()<<"\n";

        int count=std::min(10,static_cast<int>(result.topC.size()));

        for(int j=0;j<count;j++){
            int id=result.topC[j];

            if(id<0 || id>=static_cast<int>(imageids.size())){
                throw std::runtime_error("Invalid image ID");
            }

            file<<"Before-Rank-"<<j+1<<": "<<imageids[id]<<"\n";
        }

        file<<"Before-Recall@5: "<<score.recall5<<"\n";
        file<<"Before-Recall@10: "<<score.recall10<<"\n";
        file<<"Before-AP@10: "<<score.ap10<<"\n";
        file<<"\n";
    }

    file<<"MeanBeforeRecall@5: "<<summary.meanRecall5<<"\n";
    file<<"MeanBeforeRecall@10: "<<summary.meanRecall10<<"\n";
    file<<"MeanBeforeMAP@10: "<<summary.map10<<"\n";
    file<<"AverageCandidateTimeMs: "<<summary.averageSearchMs<<"\n";

    file<<"QueriesWithFewerThanC: "<<fewerthanC<<"\n";

    file.close();

    if(!file){
        throw std::runtime_error("Error writing output file");
    }
}