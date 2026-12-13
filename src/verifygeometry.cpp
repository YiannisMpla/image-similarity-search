#include "verifygeometry.hpp"
#include "matching.hpp"
#include "ranking.hpp"
#include "features.hpp"
#include "verifygt.hpp"
#include <opencv2/imgcodecs.hpp>
#include <limits>
#include <filesystem>
#include <chrono>
#include <utility>
#include <stdexcept>

//geometriki epalithefsi enos zevgous
VerifyPairResult verifyPair(const std::vector<cv::KeyPoint>& querykeys, const cv::Mat& querydesc, const std::vector<cv::KeyPoint>& candidatekeys,
    const cv::Mat& candidatedesc, const VerifyArgs& args, unsigned int seed){
    VerifyPairResult result;

    //elegxos kenon descriptors
    if(querydesc.empty() || candidatedesc.empty()){
        return result;
    }

    //antistoixia keypoints kai descriptors
    if(querydesc.rows!=static_cast<int>(querykeys.size()) ||
       candidatedesc.rows!=static_cast<int>(candidatekeys.size())){
        throw std::invalid_argument("Invalid SIFT keypoints");
    }

    //antistoixisi me Lowe
    auto matches=lowematches(querydesc,candidatedesc,args.rho);
    result.acceptedMatches=static_cast<int>(matches.size());

    //RANSAC mono an iparxoun 4 matches
    if(result.acceptedMatches<4){
        return result;
    }

    result.ransac=runransac(querykeys,candidatekeys,matches,args.tau,args.T,args.p,args.adaptive,seed);

    return result;
}

//aporripsi omografion prin tin epanakatataxi
void rejectInvalidHomographies(std::vector<VerifyGeometryCandidate>& candidates,
    int width,int height){

    if(width<=0 || height<=0){
        throw std::invalid_argument("Invalid query dimensions");
    }

    for(auto& candidate:candidates){
        if(!validHomography(candidate.ransac,width,height)){
            candidate.ransac.H.release();
            candidate.ransac.inliers.clear();
            candidate.ransac.medianError=std::numeric_limits<double>::infinity();
        }
    }
}

//epalithefsi olon ton Top C ipopsifion
VerifyTopCGeometryResult verifyTopCFeatures(const VerifyImageFeatures& query, const std::vector<int>& topC, const std::vector<VerifyImageFeatures>& candidates,
    const VerifyArgs& args,unsigned int seed,cv::Size querySize){

    if(topC.size()!=candidates.size()){
        throw std::invalid_argument("Invalid Top C features");
    }

    VerifyTopCGeometryResult result;
    std::vector<VerifyGeometryCandidate> verified;
    std::vector<RansacResult> ransacs;

    verified.reserve(topC.size());
    ransacs.reserve(topC.size());

    //xronometrisi matching, RANSAC kai ranking
    auto start=std::chrono::steady_clock::now();

    for(size_t i=0;i<topC.size();i++){
        VerifyPairResult pair=verifyPair(query.keypoints,query.descriptors,candidates[i].keypoints,candidates[i].descriptors,args,seed+static_cast<unsigned int>(i));

        //apothikefsi apotelesmatos kai arxikis thesis
        VerifyGeometryCandidate candidate;
        candidate.imageIndex=topC[i];
        candidate.initialRank=static_cast<int>(i)+1;
        candidate.acceptedMatches=pair.acceptedMatches;
        candidate.ransac=std::move(pair.ransac);

        verified.push_back(std::move(candidate));
    }

    //elegxos egkirotitas prin to ranking
    if(querySize.width>0 || querySize.height>0){
        rejectInvalidHomographies(verified,querySize.width,querySize.height);
    }

    for(const auto& candidate:verified){
        ransacs.push_back(candidate.ransac);
    }

    //nea katataxi me vasi ta telika inliers
    auto order=rerankCandidates(ransacs);

    if(order.size()!=verified.size()){
        throw std::runtime_error("Invalid geometric ranking");
    }

    result.ranked.reserve(order.size());

    for(int index:order){
        if(index<0 || index>=static_cast<int>(verified.size())){
            throw std::runtime_error("Invalid ranking index");
        }
        result.ranked.push_back(std::move(verified[index]));
    }

    auto end=std::chrono::steady_clock::now();

    result.verificationTimeMs=std::chrono::duration<double,std::milli>(end-start).count();

    return result;
}

//metatropi image ID se diadromi
std::string verifyImagePath(const VerifyArgs& args,const std::string& imageid){
    size_t slash=imageid.find('/');

    if(slash!=std::string::npos){
        std::string sequence=imageid.substr(0,slash);
        std::string number=imageid.substr(slash+1);

        if((sequence.rfind("i_",0)!=0 && sequence.rfind("v_",0)!=0) ||
           number.size()!=1 || number[0]<'1' || number[0]>'6'){
            throw std::invalid_argument("Invalid HPatches image ID");
        }

        return args.hp+"/"+sequence+"/"+number+".ppm";
    }

    if(imageid.size()<=6 || imageid.rfind("im",0)!=0 || imageid.substr(imageid.size()-4)!=".jpg"){
        throw std::invalid_argument("Invalid MIRFlickr image ID");
    }

    return args.mir+"/"+imageid;
}

//fortosi olon ton SIFT apo cache
VerifyImageFeatures loadVerifyImageFeatures(const std::string& path,const std::string& cachepath){
    VerifyImageFeatures features;

    //dimiourgia fakelou cache
    std::filesystem::create_directories(std::filesystem::path(cachepath).parent_path());

    extractSiftCached(path,cachepath,features.keypoints,features.descriptors);

    if(features.descriptors.rows!=static_cast<int>(features.keypoints.size())){
        throw std::runtime_error("Invalid cached SIFT features");
    }

    return features;
}

//epalithefsi Top C enos query me pragmatikes eikones
VerifyTopCGeometryResult verifyQueryGeometry(const VerifyArgs& args,const VerifyData& data,const VerifyQueryResult& query){
    std::string queryid=query.sequence+"/1";
    std::string querypath=verifyImagePath(args,queryid);
    std::string querycache=(std::filesystem::path("build/sift_cache")/(queryid+".bin")).string();

    //diastaseis query gia elegxo gonion
    cv::Mat queryimage=cv::imread(querypath,cv::IMREAD_GRAYSCALE);

    if(queryimage.empty()){
        throw std::runtime_error("Cannot read query image");
    }

    VerifyImageFeatures queryfeatures=loadVerifyImageFeatures(querypath,querycache);

    if(queryfeatures.descriptors.empty()){
        throw std::runtime_error("No query SIFT descriptors");
    }

    std::vector<VerifyImageFeatures> candidates;
    candidates.reserve(query.topC.size());

    //fortosi SIFT ektos xronometrisis
    for(int index:query.topC){
        if(index<0 || index>=static_cast<int>(data.imageids.size())){
            throw std::runtime_error("Invalid candidate index");
        }

        const std::string& imageid=data.imageids[index];
        std::string path=verifyImagePath(args,imageid);
        std::string cache=(std::filesystem::path("build/sift_cache")/(imageid+".bin")).string();

        candidates.push_back(loadVerifyImageFeatures(path,cache));
    }

    //xronometrisi mono matching, RANSAC kai ranking
    return verifyTopCFeatures(queryfeatures,query.topC,candidates,args,
        static_cast<unsigned int>(args.seed),queryimage.size());
}
