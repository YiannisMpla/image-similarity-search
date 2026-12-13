#include "verifysearch.hpp"
#include "exact.hpp"
#include "lsh.hpp"
#include "hypercube.hpp"
#include "ivfflat.hpp"
#include "ivfpq.hpp"
#include "features.hpp"
#include "bovw.hpp"
#include <chrono>
#include <memory>
#include <set>
#include <stdexcept>

//kataskevi evretiriou 1 fora
VerifySearch createVerifySearch(const VerifyArgs& args,const cv::Mat& database){
    unsigned int seed=static_cast<unsigned int>(args.seed);
    int C=args.C;

    if(args.method=="exact"){
        return [database,C](const cv::Mat& query){
            return exactsearch(query,database,C);
        };
    }

    if(args.method=="lsh"){
        auto index=std::make_shared<LSHsearch>(
            database,args.k,args.L,args.w,seed
        );
        return [index,C](const cv::Mat& query){
            return index->searchtopC(query,C);
        };
    }

    if(args.method=="hypercube"){
        auto index=std::make_shared<HypercubeSearch>(
            database,args.kproj,args.w,args.probes,args.M,seed
        );

        return [index,C](const cv::Mat& query){
            return index->searchtopC(query,C);
        };
    }

    if(args.method=="ivfflat"){
        auto index=std::make_shared<IVFFlatsearch>(
            database,args.kclusters,args.nprobe,seed
        );

        return [index,C](const cv::Mat& query){
            return index->searchtopC(query,C);
        };
    }

    if(args.method=="ivfpq"){
        auto index=std::make_shared<IVFPQsearch>(
            database,args.kclusters,args.nprobe,args.M,args.nbits,seed
        );
        return [index,C](const cv::Mat& query){
            return index->searchtopC(query,C);
        };
    }

    throw std::invalid_argument("Unknown search method");
}

//anazitisi olon ton queries
std::vector<VerifyQueryResult> runVerifySearch(const VerifyArgs& args,const VerifyData& data){
    VerifySearch search=createVerifySearch(args,data.database);
    std::vector<VerifyQueryResult> results;

    for(const auto& sequence:data.queries){
        std::string path=args.hp+"/"+sequence+"/1.ppm";
        cv::Mat descriptors=extractSift(path);

        if(descriptors.empty()){
            throw std::runtime_error("No SIFT descriptors: "+sequence);
        }

        cv::Mat query=buildbow(descriptors,data.centers);

        //xronos mono tis anazitisis
        auto start=std::chrono::steady_clock::now();
        std::vector<int> topC=search(query);
        auto end=std::chrono::steady_clock::now();

        double ms=std::chrono::duration<double,std::milli>(end-start).count();

        //elegxos apotelesmaton
        if(static_cast<int>(topC.size())>args.C){
            throw std::runtime_error("Too many search results");
        }

        std::set<int> unique;

        for(int id:topC){
            if(id<0 || id>=data.database.rows || !unique.insert(id).second){
                throw std::runtime_error("Invalid search result");
            }
        }

        results.push_back({sequence,std::move(topC),ms});
    }
    return results;
}