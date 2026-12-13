#include "verifydata.hpp"
#include "dataset.hpp"
#include "saved.hpp"
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace fs=std::filesystem;

//anagnosi periexomenou arxeiou
static std::string readcontent(const std::string& path){
    std::ifstream file(path,std::ios::binary);

    if(!file){
        throw std::runtime_error("Cannot open file: "+path);
    }
    return std::string( std::istreambuf_iterator<char>(file),std::istreambuf_iterator<char>());
}

//stoixeia eikonas gia elegxo cache
static std::string imageinfo(const std::string& path,const std::string& id){
    return "\n"+id+
        ":"+std::to_string(fs::file_size(path))+
        ":"+std::to_string(fs::last_write_time(path).time_since_epoch().count());
}

//fortosi k-means kai BoVW vasis
VerifyData loadVerifyData(const VerifyArgs& args){
    VerifyData data;

    //anagnosi split
    auto sequences=readsplit(args.split);
    auto trainseq=filtersequences(sequences,"train");
    data.queries=filtersequences(sequences,args.set);

    if(trainseq.empty() || data.queries.empty()){
        throw std::runtime_error("Empty training or query set");
    }

    //metadata training
    std::string trainingid=fs::canonical(args.hp).string()+
        "\n"+readcontent(args.split);

    for(const auto& sequence:trainseq){
        for(int i=1;i<=6;i++){
            std::string id=sequence+"/"+std::to_string(i);
            std::string path=args.hp+"/"+id+".ppm";
            trainingid+=imageinfo(path,id);
        }
    }

    //fortosi kentron k-means
    std::string centerspath="build/centers_K"+std::to_string(args.vocab)+
        "_S"+std::to_string(args.S)+
        "_seed"+std::to_string(args.seed)+".bin";

    if(!fs::exists(centerspath) || !fs::exists(centerspath+".meta") || readcontent(centerspath+".meta")!=trainingid){
        throw std::runtime_error("Missing or outdated centers cache");
    }
    data.centers=loadcenters(centerspath);

    if(data.centers.rows!=args.vocab || data.centers.cols!=128 || data.centers.type()!=CV_32F){
        throw std::runtime_error("Invalid cached centers");
    }

    //diadromi vasis BoVW
    std::string dbpath="build/database_"+args.set+ "_D"+std::to_string(args.D)+ "_K"+std::to_string(args.vocab)+
        "_S"+std::to_string(args.S)+ "_seed"+std::to_string(args.seed)+".bin";

    //metadata vasis
    std::string dbid=trainingid+"\n"+ fs::canonical(args.mir).string()+"\n"+
        args.set+"\n"+ std::to_string(args.D)+"\n"+
        std::to_string(fs::last_write_time(centerspath).time_since_epoch().count());

    for(const auto& sequence:data.queries){
        for(int i=2;i<=6;i++){
            std::string id=sequence+"/"+std::to_string(i);
            std::string path=args.hp+"/"+id+".ppm";
            dbid+=imageinfo(path,id);
        }
    }

    if(!fs::exists(dbpath) || !fs::exists(dbpath+".meta")){
        throw std::runtime_error("Missing database cache");
    }

    //elegxos MIR_LAST kai metadata
    std::ifstream metafile(dbpath+".meta",std::ios::binary);
    std::string firstline;

    if(!std::getline(metafile,firstline) || firstline.rfind("MIR_LAST=",0)!=0){
        throw std::runtime_error("Invalid database metadata");
    }

    std::istringstream parser(firstline.substr(9));
    int lastindex=0;
    std::string extra;

    if(!(parser>>lastindex) || (parser>>extra) || lastindex<args.D || lastindex>25000){
        throw std::runtime_error("Invalid MIR_LAST");
    }

    //metadata MIRFlickr
    std::string mirinfo="\n"+std::to_string(lastindex);

    for(int i=1;i<=lastindex;i++){
        std::string filename="im"+std::to_string(i)+".jpg";
        std::string path=args.mir+"/"+filename;
        mirinfo+=imageinfo(path,std::to_string(i));
    }

    std::string savedid(
        std::istreambuf_iterator<char>{metafile},
        std::istreambuf_iterator<char>{}
    );

    if(savedid!=dbid+mirinfo){
        throw std::runtime_error("Outdated database cache");
    }

    //fortosi BoVW vasis
    loaddatabase(dbpath,data.database,data.imageids);
    int hpcount=static_cast<int>(data.queries.size())*5;
    int mircount=data.database.rows-hpcount;

    if(data.database.type()!=CV_32F || data.database.cols!=args.vocab || mircount<=0 || mircount>args.D || (args.D!=25000 && mircount!=args.D) ||
        data.database.rows!=static_cast<int>(data.imageids.size())){
        throw std::runtime_error("Invalid cached database");
    }

    //elegxos HPatches image IDs
    int index=0;

    for(const auto& sequence:data.queries){
        for(int i=2;i<=6;i++){
            std::string expected=sequence+"/"+std::to_string(i);
            if(data.imageids[index++]!=expected){
                throw std::runtime_error("Invalid cached image IDs");
            }
        }
    }

    return data;
}