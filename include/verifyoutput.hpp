#pragma once
#include "verifyargs.hpp"
#include "verifysearch.hpp"
#include "verifyinitial.hpp"
#include "verifygeometry.hpp"
#include "verifymetrics.hpp"
#include "verifygt.hpp"
#include <string>
#include <vector>

//apothikeusi olon ton apotelesmaton verify
void saveVerificationResults(const std::string& path, const VerifyArgs& args, const std::vector<VerifyQueryResult>& results, const std::vector<std::string>& imageids,
    const VerifyInitialSummary& initial, const std::vector<VerifyTopCGeometryResult>& geometryResults, const VerifyAfterSummary& after, const VerifyGTSummary& gt);
