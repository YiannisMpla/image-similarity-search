#pragma once
#include "verifygeometry.hpp"
#include <limits>
#include <vector>

//apotelesmata elegxou omografion
struct VerifyGTSummary{
    int totalPairs=0;
    int validPairs=0;
    int accuratePairs=0;

    double validHomographyRate=0.0;
    double accurateHomographyRate5px=0.0;
    double meanCornerErrorPx=std::numeric_limits<double>::quiet_NaN();
};

bool validHomography(const RansacResult& result);
bool validHomography(const RansacResult& result,int width,int height);

//axiologisi me ground truth HPatches
VerifyGTSummary evaluateGroundTruth(const VerifyArgs& args, const VerifyData& data, const std::vector<VerifyQueryResult>& before,
    const std::vector<VerifyTopCGeometryResult>& after);
