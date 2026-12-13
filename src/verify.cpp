#include <iostream>
#include <exception>
#include "verifyargs.hpp"
#include "verifydata.hpp"
#include "verifysearch.hpp"
#include "verifygeometry.hpp"
#include "verifymetrics.hpp"
#include "verifygt.hpp"
#include "verifyoutput.hpp"
#include <cmath>
#include <utility>
#include <algorithm>
#include "verifyinitial.hpp"
#include "verifymatches.hpp"

int main(int argc,char* argv[]){
    try{
        VerifyArgs args=parseVerifyArgs(argc,argv);

        std::cout<<"Verify arguments: OK\n";
        std::cout<<"Method: "<<args.method<<"\n";
        std::cout<<"Set: "<<args.set<<"\n";
        std::cout<<"Vocab: "<<args.vocab<<"\n";
        std::cout<<"S: "<<args.S<<"\n";
        std::cout<<"D: "<<args.D<<"\n";
        std::cout<<"C: "<<args.C<<"\n";
        std::cout<<"Rho: "<<args.rho<<"\n";
        std::cout<<"Tau: "<<args.tau<<"\n";
        std::cout<<"T: "<<args.T<<"\n";
        std::cout<<"Adaptive: "<<args.adaptive<<"\n";

        //fortosi dedomenon anazitisis
        VerifyData data=loadVerifyData(args);

        if(data.queries.size()!=23){
            throw std::runtime_error("Expected 23 queries");
        }

        std::cout<<"Verify Data: OK\n";
        std::cout<<"Queries: "<<data.queries.size()<<"\n";
        std::cout<<"Centers: "<<data.centers.rows<<" x "<<data.centers.cols<<"\n";
        std::cout<<"Database: "<<data.database.rows<<" x "<<data.database.cols<<"\n";
        std::cout<<"Image IDs: "<<data.imageids.size()<<"\n";

        //anazitisi Top C
        auto results=runVerifySearch(args,data);

        for(const auto& result:results){
            std::cout<<"Query: "<<result.sequence<<" | Top C: "<<result.topC.size()<<" | Search time: "<<result.searchTimeMs<<" ms\n";
        }

        //emfanisi protou query gia elegxo
        if(!results.empty()){
            const auto& first=results.front();
            int count=std::min(10,static_cast<int>(first.topC.size()));
            std::cout<<"\nFirst query: "<<first.sequence<<"\n";

            for(int i=0;i<count;i++){
                std::cout<<"Rank-"<<i+1<<": "<<data.imageids[first.topC[i]]<<"\n";
            }
        }

        //arxikes metrices kai apothikeusi
        VerifyInitialSummary initial=evaluateInitial(results,data.imageids);

        //geometriki epalithefsi olon ton queries
        std::vector<VerifyTopCGeometryResult> geometryResults;
        geometryResults.reserve(results.size());

        for(const auto& result:results){
            VerifyTopCGeometryResult geometry=verifyQueryGeometry(args,data,result);

            std::cout<<"Query: "<<result.sequence
                    <<" | Verified: "<<geometry.ranked.size()
                    <<" | Verification time: "<<geometry.verificationTimeMs
                    <<" ms\n";

            geometryResults.push_back(std::move(geometry));
        }

        //metrikes katataxis Lowe matches
        VerifyMatchesSummary matches=evaluatematches(results,geometryResults,data.imageids);
        printmatchesSummary(std::cout,matches);

        //metrikes meta tin epanakatataxi
        VerifyAfterSummary after=evaluateAfter(results,geometryResults,data.imageids);

        //axiologisi omografion me ground truth
        VerifyGTSummary gt=evaluateGroundTruth(args,data,results,geometryResults);

        //apothikeusi telikon apotelesmaton
        saveVerificationResults(
            args.output,args,results,data.imageids,
            initial,geometryResults,after,gt
        );

        std::cout<<"ValidHomographyRate: "<<gt.validHomographyRate<<"\n";
        std::cout<<"AccurateHomographyRate5px: "<<gt.accurateHomographyRate5px<<"\n";

        if(std::isnan(gt.meanCornerErrorPx)){
            std::cout<<"MeanCornerErrorPx: NA\n";
        }
        else{
            std::cout<<"MeanCornerErrorPx: "<<gt.meanCornerErrorPx<<"\n";
        }

        std::cout<<"MeanAfterRecall@5: "<<after.meanRecall5<<"\n";
        std::cout<<"MeanAfterRecall@10: "<<after.meanRecall10<<"\n";
        std::cout<<"MeanAfterMAP@10: "<<after.map10<<"\n";
        std::cout<<"AverageVerificationTimeMs: "<<after.averageVerificationTimeMs<<"\n";
        std::cout<<"AverageTotalTimeMs: "<<after.averageTotalTimeMs<<"\n";

        std::cout<<"\nMean Recall@5: "<<initial.meanRecall5<<"\n";
        std::cout<<"Mean Recall@10: "<<initial.meanRecall10<<"\n";
        std::cout<<"mAP@10: "<<initial.map10<<"\n";
        std::cout<<"Average search time (ms): "<<initial.averageSearchMs<<"\n";
        std::cout<<"Verification results saved: "<<args.output<<"\n";

        return 0;
    }
    catch(const std::exception& e){
        std::cerr<<"Error: "<<e.what()<<"\n";
        return 1;
    }
}
