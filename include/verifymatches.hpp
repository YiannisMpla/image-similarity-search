#pragma once
#include "verifygeometry.hpp"
#include <vector>
#include <string>
#include <ostream>

//katataxi me vasi ta Lowe matches
std::vector<int> rankbymatches(const VerifyTopCGeometryResult& geometry);

//metrics enos query
struct VerifyMatchesScore{
    double recall5=0.0;
    double recall10=0.0;
    double ap10=0.0;
};

//mesoi oroi olon ton queries
struct VerifyMatchesSummary{
    std::vector<VerifyMatchesScore> scores;
    double meanRecall5=0.0;
    double meanRecall10=0.0;
    double map10=0.0;
};

VerifyMatchesSummary evaluatematches(
    const std::vector<VerifyQueryResult>& before,
    const std::vector<VerifyTopCGeometryResult>& geometry,
    const std::vector<std::string>& imageids
);

//emfanisi metrion Lowe matches
void printmatchesSummary(std::ostream& out,const VerifyMatchesSummary& summary);
