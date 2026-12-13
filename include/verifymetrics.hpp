#pragma once
#include "verifygeometry.hpp"
#include <vector>

//metrices meta tin epanakatataxi
struct VerifyAfterScore{
    double recall5=0.0;
    double recall10=0.0;
    double ap10=0.0;
};

//mesoi oroi kai xronoi
struct VerifyAfterSummary{
    std::vector<VerifyAfterScore> scores;
    double meanRecall5=0.0;
    double meanRecall10=0.0;
    double map10=0.0;
    double averageVerificationTimeMs=0.0;
    double averageTotalTimeMs=0.0;
};

VerifyAfterSummary evaluateAfter(
    const std::vector<VerifyQueryResult>& before,
    const std::vector<VerifyTopCGeometryResult>& after,
    const std::vector<std::string>& imageids
);
