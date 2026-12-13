#pragma once
#include "verifysearch.hpp"
#include <string>
#include <vector>

//metrices arxikis katataxis
struct VerifyInitialScore{
    double recall5=0.0;
    double recall10=0.0;
    double ap10=0.0;
};

struct VerifyInitialSummary{
    std::vector<VerifyInitialScore> scores;
    double meanRecall5=0.0;
    double meanRecall10=0.0;
    double map10=0.0;
    double averageSearchMs=0.0;
};

VerifyInitialSummary evaluateInitial(const std::vector<VerifyQueryResult>& results,const std::vector<std::string>& imageids);

void saveInitialResults(const std::string& path, const VerifyArgs& args,const std::vector<VerifyQueryResult>& results,
    const std::vector<std::string>& imageids,const VerifyInitialSummary& summary
);