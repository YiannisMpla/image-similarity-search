#include <iostream>
#include <string>
#include <stdexcept>
#include "dataset.hpp"
#include "features.hpp"
#include "kmeans.hpp"
#include "bovw.hpp"
#include <random>
#include <chrono>
#include "saved.hpp"
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>
#include <sstream>
#include "exact.hpp"
#include "metrics.hpp"
#include "lsh.hpp"
#include "hypercube.hpp"
#include "ivfflat.hpp"
#include "ivfpq.hpp"

int main(int argc, char* argv[]){
    //statheres rithmiseis OpenCV
    cv::setUseOptimized(false);
    cv::setNumThreads(1);
    //parametroi ektelesis tou programmatos
    std::string hppath,mirpath,splitpath;
    std::string ddataset,outputpath,search_method;

    int vocab=0, S=0, D=0, seed=0;

    //LSH
    int k=4, L=5;
    double w=0.05;

    //Hypercube
    int kproj=10, probes=10;

    //IVFFlat και IVFPQ
    int kclusters=0, nprobe=5, nbits=8;

    //-M: diaforetiki simasia ana methodo
    int M=-1;

    //diavasma kai elegxos orismaton apto terminal
    try{
        for(int i=1; i<argc;i++){
            std::string argument=argv[i];

            //pairnei tin timi pou akolouthei mia parametro
            auto nextValue=[&]() -> std::string{
                if(i+1>=argc)
                    throw std::runtime_error("Missing value for " + argument);

                return argv[++i];
            };

            if(argument == "-hp")
                hppath=nextValue();
            else if(argument == "-mir")
                mirpath=nextValue();
            else if(argument == "-split")
                splitpath=nextValue();
            else if(argument == "-vocab")
                vocab=std::stoi(nextValue());
            else if(argument == "-S")
                S=std::stoi(nextValue());
            else if(argument == "-D")
                D=std::stoi(nextValue());
            else if(argument == "-set")
                ddataset=nextValue();
            else if(argument == "-o")
                outputpath=nextValue();
            else if(argument == "-seed")
                seed=std::stoi(nextValue());

            else if(argument == "-k")
                k=std::stoi(nextValue());
            else if(argument == "-L")
                L=std::stoi(nextValue());
            else if(argument == "-w")
                w=std::stod(nextValue());
            else if(argument == "-kproj")
                kproj=std::stoi(nextValue());
            else if(argument == "-M")
                M=std::stoi(nextValue());
            else if(argument == "-probes")
                probes=std::stoi(nextValue());
            else if(argument == "-kclusters")
                kclusters=std::stoi(nextValue());
            else if(argument == "-nprobe")
                nprobe=std::stoi(nextValue());
            else if(argument == "-nbits")
                nbits=std::stoi(nextValue());

            else if(argument == "-exact" || argument == "-lsh" ||
                    argument == "-hypercube" || argument == "-ivfflat" || argument == "-ivfpq"){

                if(!search_method.empty())
                    throw std::runtime_error("Choose only one search method");

                search_method=argument;
            }
            else{
                throw std::runtime_error("Unknown argument: " + argument);
            }
        }

        //elegxos ipoxreotikon parametron
        if(hppath.empty() || mirpath.empty() ||
            splitpath.empty() || outputpath.empty() ||
            vocab <= 0 || S <= 0 || search_method.empty()) {
            throw std::runtime_error("Missing required parameters");
        }

        if(ddataset!= "validation" && ddataset!= "test")
            throw std::runtime_error("Invalid dataset set");

        if(D!=1000 && D!=5000 &&
            D!= 10000 && D!=25000)
            throw std::runtime_error("Invalid D value");

        if(k<=0 || L<=0 || w<=0 || kproj<=0 || probes<=0 ||
            kclusters<0 || nprobe<=0 || nbits<=0 || M==0 || M<-1){
            throw std::runtime_error("Invalid method parameter");
        }

        if(M==-1)
            M=(search_method == "-ivfpq") ? 16 : 500;

        if(search_method == "-ivfpq" && vocab % M!=0)
            throw std::runtime_error("K (-vocab) must be divisible by M");

        //anagnosi kai elegxos tou split.txt
        auto sequences = readsplit(splitpath);
        //epilogi akolouthion gia validation i test
        auto selectedseq=filtersequences(sequences,ddataset);

        //cout parametron gia dokimi.
        std::cout<<"HPatches: "<<hppath<<'\n';
        std::cout<<"MIRFlickr: "<<mirpath<<'\n';
        std::cout<<"Split: "<<splitpath<<'\n';
        std::cout<<"Vocab: "<<vocab<<'\n';
        std::cout<<"S: "<<S<<'\n';
        std::cout<<"D: "<<D<<'\n';
        std::cout<<"Set: "<<ddataset<<'\n';
        std::cout<<"Output: "<<outputpath<<'\n';
        std::cout<<"Seed: "<<seed<<'\n';
        std::cout<<"Method: "<<search_method<<'\n';
        std::cout<<"M: "<<M<<'\n';
        std::cout<<"Total sequences: "<<sequences.size()<<'\n';
        std::cout<<"Selected sequences: "<<selectedseq.size()<<'\n';

        //epilogi akolouthion ekpaideusis
        auto trainseq=filtersequences(sequences,"train");

        if(trainseq.empty()){
            throw std::runtime_error("No training sequences");
        }

        //stoixeia dataset gia elegxo cache
        std::ifstream splitfile(splitpath);

        if(!splitfile){
            throw std::runtime_error("Cannot open split file");
        }

        std::string splitcontent(
            (std::istreambuf_iterator<char>(splitfile)),
            std::istreambuf_iterator<char>()
        );
        std::string trainingid=std::filesystem::canonical(hppath).string()
            +"\n"+splitcontent;

        //stoixeia training eikonon gia elegxo allagon
        for(const auto& sequence:trainseq){
            for(int i=1;i<=6;i++){
                std::string path=hppath+"/"+sequence+"/"+std::to_string(i)+".ppm";

                trainingid+="\n"+sequence+"/"+std::to_string(i);
                trainingid+=":"+std::to_string(std::filesystem::file_size(path));
                trainingid+=":"+std::to_string(
                    std::filesystem::last_write_time(path).time_since_epoch().count()
                );
            }
        }

        std::string centerspath="build/centers_K"+std::to_string(vocab)
            +"_S"+std::to_string(S)
            +"_seed"+std::to_string(seed)+".bin";

        //elegxos an to cache antistoixei sta training data
        std::string metapath=centerspath+".meta";
        bool validcache=false;
        if(std::filesystem::exists(centerspath) && std::filesystem::exists(metapath)){
            std::ifstream metafile(metapath,std::ios::binary);
            std::string savedid(
                (std::istreambuf_iterator<char>(metafile)),
                std::istreambuf_iterator<char>()
            );
            validcache=(savedid==trainingid);
        }

        auto start=std::chrono::steady_clock::now();
        cv::Mat centers;

        if(validcache){
            //fortosi apothikeumenon kentron
            centers=loadcenters(centerspath);
            if(centers.rows!=vocab || centers.cols!=128){
                throw std::runtime_error("Invalid saved centers dimensions");
            }
            std::cout<<"Loaded saved k-means centers\n";
        }
        else{
            //eksagogi SIFT apo oles tis eikones training
            int totalImgs=0;

            //arxikopoiisi tyxaiotitas me stathero seed
            std::mt19937 rng(seed);
            //save descriptors gia kmeans
            cv::Mat trainingDescriptors;

            for(const auto& sequence:trainseq){
                for(int i=1;i<=6;i++){
                    std::string path=hppath+"/"+sequence+"/"+std::to_string(i)+".ppm";
                    cv::Mat descriptors=extractSift(path);
                    //dialegma mexri S descriptors ana eikona
                    cv::Mat sampled=sampleDescriptors(descriptors,S,rng);
                    trainingDescriptors.push_back(sampled);

                    totalImgs++;
                    //emfanisi proodou kathe 10 eikones gia sigouria
                    if(totalImgs%10==0){
                        std::cout<<"Processed: "<<totalImgs<<"/420"<<std::endl;
                    }
                }
            }

            std::cout<<"Training descriptors: "<<trainingDescriptors.rows<<" x "<<trainingDescriptors.cols<<'\n';
            std::cout<<"Training images: "<<totalImgs<<'\n';

            //ekpaideusi kai apothikeusi kentron
            std::filesystem::remove(metapath);
            centers=kmeans(trainingDescriptors,vocab,50,rng);
            savecenters(centers,centerspath);

            //apothikeusi stoixeion training
            std::ofstream metafile(metapath,std::ios::binary);
            if(!metafile){
                throw std::runtime_error("Cannot save training metadata");
            }
            metafile<<trainingid;

            if(!metafile){
                throw std::runtime_error("Error writing training metadata");
            }
            std::cout<<"Saved k-means centers\n";
        }

        auto end=std::chrono::steady_clock::now();

        double seconds=std::chrono::duration<double>(end-start).count();

        std::cout<<"K-means centers: "<<centers.rows<<" x "<<centers.cols<<'\n';
        std::cout<<"K-means time: "<<seconds<<" seconds\n";

        //arxeio apothikeusis vasis
        std::string dbpath="build/database_"+ddataset+
            "_D"+std::to_string(D)+
            "_K"+std::to_string(vocab)+
            "_S"+std::to_string(S)+
            "_seed"+std::to_string(seed)+".bin";

        //stoixeia gia elegxo cache vasis
        std::string dbmetapath=dbpath+".meta";

        std::string dbid=trainingid+"\n"
            +std::filesystem::canonical(mirpath).string()+"\n"
            +ddataset+"\n"
            +std::to_string(D)+"\n"
            +std::to_string(std::filesystem::last_write_time(centerspath).time_since_epoch().count());

        //elegxos eikonon HPatches tis vasis
        for(const auto& sequence:selectedseq){
            for(int i=2;i<=6;i++){
                std::string path=hppath+"/"+sequence+"/"+std::to_string(i)+".ppm";

                dbid+="\n"+sequence+"/"+std::to_string(i);
                dbid+=":"+std::to_string(std::filesystem::file_size(path));
                dbid+=":"+std::to_string(
                    std::filesystem::last_write_time(path).time_since_epoch().count()
                );
            }
        }

        //stoixeia eikonon MIRFlickr gia elegxo cache
        auto mirinfo=[&](int lastindex){
            std::string info="\n"+std::to_string(lastindex);

            for(int i=1;i<=lastindex;i++){
                std::string path=mirpath+"/im"+std::to_string(i)+".jpg";

                info+="\n"+std::to_string(i);
                info+=":"+std::to_string(std::filesystem::file_size(path));
                info+=":"+std::to_string(
                    std::filesystem::last_write_time(path).time_since_epoch().count()
                );
            }

            return info;
        };

        //kataskevi vasis anazitisis HPatches
        cv::Mat database;
        std::vector<std::string> imageids;

        //elegxos egkyrotitas cache vasis
        bool validdbcache=false;

        if(std::filesystem::exists(dbpath) && std::filesystem::exists(dbmetapath)){
            std::ifstream metafile(dbmetapath,std::ios::binary);
            std::string firstline;

            if(std::getline(metafile,firstline) && firstline.rfind("MIR_LAST=",0)==0){
                std::istringstream parser(firstline.substr(9));
                int cachedlast=0;
                std::string extra;

                if((parser>>cachedlast) && !(parser>>extra) && cachedlast>=D && cachedlast<=25000){
                    std::string savedid(
                        (std::istreambuf_iterator<char>(metafile)),
                        std::istreambuf_iterator<char>()
                    );

                    validdbcache=(savedid==dbid+mirinfo(cachedlast));
                }
            }
        }

        std::cout<<"Database cache valid: "<<validdbcache<<'\n';

        //fortosi vasis apo cache i anakataskevi se periptosi sfalma
        if(validdbcache){
            try{
                //fortosi apothikeumenis vasis
                loaddatabase(dbpath,database,imageids);

                //elegxos diastaseon kai typou vasis
                int hpcount=static_cast<int>(selectedseq.size())*5;
                int mircount=database.rows-hpcount;

                if((D!=25000 && mircount!=D) || (D==25000 && (mircount<=0 || mircount>D)) ||
                database.cols!=vocab || database.type()!=CV_32F || database.rows!=static_cast<int>(imageids.size())){
                    throw std::runtime_error("Invalid cached database");
                }

                std::cout<<"Loaded saved database\n";
            }
            catch(const std::exception& error){
                std::cout<<"Database cache error: "<<error.what()<<'\n';
                validdbcache=false;
                database.release();
                imageids.clear();
            }
        }

        if(!validdbcache){
            //eikones 2-6 kathe akolouthias
            for(const auto& sequence:selectedseq){
                for(int i=2;i<=6;i++){
                    std::string path=hppath+"/"+sequence+"/"+std::to_string(i)+".ppm";
                    cv::Mat descriptors=extractSift(path);
                    cv::Mat imgvec=buildbow(descriptors,centers);

                    database.push_back(imgvec);
                    imageids.push_back(sequence+"/"+std::to_string(i));
                }
            }

            //prostiki D eikonon MIRFlickr
            int added=0;
            int lastmirindex=0;

            for(int i=1;i<=25000 && added<D;i++){
                std::string filename="im"+std::to_string(i)+".jpg";
                std::string path=mirpath+"/"+filename;

                cv::Mat descriptors=extractSift(path);
                lastmirindex=i;

                //paraleipsi eikonon xoris SIFT
                if(descriptors.empty()){
                    continue;
                }

                cv::Mat imgvec=buildbow(descriptors,centers);

                database.push_back(imgvec);
                imageids.push_back(filename);
                added++;

                if(added%100==0){
                    std::cout<<"MIRFlickr processed: "<<added<<"/"<<D<<'\n';
                }
            }

            if(added<D && D!=25000){
                throw std::runtime_error("Not enough MIRFlickr images with SIFT descriptors");
            }

            //elegxos eikonon MIRFlickr pou exetastikan
            dbid+=mirinfo(lastmirindex);

            //apothikeusi vasis kai metadata
            std::filesystem::remove(dbmetapath);
            savedatabase(database,imageids,dbpath);

            std::ofstream dbmetafile(dbmetapath,std::ios::binary);

            if(!dbmetafile){
                throw std::runtime_error("Cannot save database metadata");
            }

            dbmetafile<<"MIR_LAST="<<lastmirindex<<'\n'<<dbid;
            dbmetafile.close();

            if(!dbmetafile){
                throw std::runtime_error("Error writing database metadata");
            }

            std::cout<<"Saved database: "<<dbpath<<'\n';
        }

        //elegxos diastaseon vasis
        int hpcount=static_cast<int>(selectedseq.size())*5;
        int mircount=database.rows-hpcount;

        if(database.rows!=static_cast<int>(imageids.size()) || (D!=25000 && mircount!=D) ||
        (D==25000 && (mircount<=0 || mircount>D)) || database.cols!=vocab){
            throw std::runtime_error("Invalid database dimensions");
        }

        std::cout<<"MIRFlickr images used: "<<mircount<<'\n';
        std::cout<<"Database vectors: "<<database.rows<<" x "<<database.cols<<'\n';
        std::cout<<"Database image ids: "<<imageids.size()<<'\n';


        //anazitisi ton queries me exact search
        if(search_method=="-exact"){
            std::ofstream outfile(outputpath);
            if(!outfile){
                throw std::runtime_error("Cannot open output file");
            }
            outfile<<"Exact Search\n";

            double totaltime=0.0;
            double totalrecall5=0.0;
            double totalrecall10=0.0;
            double totalap10=0.0;
            double illuminationtime=0.0;
            double viewpointtime=0.0;
            int illuminationqueries=0;
            int viewpointqueries=0;

            for(const auto& sequence:selectedseq){
                //dimiourgia dianismatos query
                std::string path=hppath+"/"+sequence+"/1.ppm";
                cv::Mat descriptors=extractSift(path);

                if(descriptors.empty()){
                    throw std::runtime_error("No SIFT descriptors for query: "+sequence);
                }

                cv::Mat query=buildbow(descriptors,centers);

                //metrisi xronou mono tis anazitisis
                auto startsearch=std::chrono::steady_clock::now();
                std::vector<int> results=exactsearch(query,database);
                auto endsearch=std::chrono::steady_clock::now();

                double searchtime=std::chrono::duration<double,std::milli>(
                    endsearch-startsearch
                ).count();

                totaltime+=searchtime;
                //gia tous xronous ton illumination kai viewpoint
                if(sequence.rfind("i_",0)==0){
                    illuminationtime+=searchtime;
                    illuminationqueries++;
                }
                else if(sequence.rfind("v_",0)==0){
                    viewpointtime+=searchtime;
                    viewpointqueries++;
                }

                //ipologismos metrikon query
                double recall5=recall(results,imageids,sequence,5);
                double recall10=recall(results,imageids,sequence,10);
                double ap10=averageprecision10(results,imageids,sequence);

                totalrecall5+=recall5;
                totalrecall10+=recall10;
                totalap10+=ap10;

                //apothikeusi top 10
                outfile<<"Query: "<<sequence<<'\n';
                for(int i=0;i<static_cast<int>(results.size());i++){
                    outfile<<"Rank-"<<i+1<<": "<<imageids[results[i]]<<'\n';
                }
                outfile<<"Recall@5: "<<recall5<<'\n';
                outfile<<"Recall@10: "<<recall10<<'\n';
                outfile<<"AP@10: "<<ap10<<'\n';
                outfile<<'\n';
            }

            double queries=static_cast<double>(selectedseq.size());

            outfile<<"Mean Recall@5: "<<totalrecall5/queries<<'\n';
            outfile<<"Mean Recall@10: "<<totalrecall10/queries<<'\n';
            outfile<<"mAP@10: "<<totalap10/queries<<'\n';
            outfile<<"Average query time: "<<totaltime/queries<<'\n';
            outfile<<"Average illumination query time: "<<illuminationtime/illuminationqueries<<'\n';
            outfile<<"Average viewpoint query time: "<<viewpointtime/viewpointqueries<<'\n';
            outfile.close();

            if(!outfile){
                throw std::runtime_error("Error writing output file");
            }
            std::cout<<"Exact Search results saved: "<<outputpath<<'\n';
        }

        //anazitisi me LSH
        if(search_method=="-lsh"){
            LSHsearch lsh(database,k,L,w,static_cast<unsigned int>(seed));

            std::cout<<"LSH index built successfully\n";
            //arxeio apotelesmaton LSH
            std::ofstream outfile(outputpath);
            if(!outfile){
                throw std::runtime_error("Cannot open output file");
            }

            outfile<<"LSH\n";

            //sinolika statistika
            double totaltime=0.0;
            double totalrecall5=0.0;
            double totalrecall10=0.0;
            double totalap10=0.0;
            int fewerthan10=0;
            double illuminationtime=0.0;
            double viewpointtime=0.0;
            int illuminationqueries=0;
            int viewpointqueries=0;

            //anazitisi queries me LSH
            for(const auto& sequence:selectedseq){
                std::string path=hppath+"/"+sequence+"/1.ppm";
                cv::Mat descriptors=extractSift(path);

                if(descriptors.empty()){
                    throw std::runtime_error("No SIFT descriptors for query: "+sequence);
                }

                cv::Mat query=buildbow(descriptors,centers);
                //metrisi xronou anazitisis
                auto startsearch=std::chrono::steady_clock::now();
                std::vector<int> results=lsh.searchtop10(query);
                auto endsearch=std::chrono::steady_clock::now();

                double searchtime=std::chrono::duration<double,std::milli>(
                    endsearch-startsearch
                ).count();

                totaltime+=searchtime;

                if(sequence.rfind("i_",0)==0){
                    illuminationtime+=searchtime;
                    illuminationqueries++;
                }
                else if(sequence.rfind("v_",0)==0){
                    viewpointtime+=searchtime;
                    viewpointqueries++;
                }

                //ipologismos metrikon
                double recall5=recall(results,imageids,sequence,5);
                double recall10=recall(results,imageids,sequence,10);
                double ap10=averageprecision10(results,imageids,sequence);

                totalrecall5+=recall5;
                totalrecall10+=recall10;
                totalap10+=ap10;

                //queries me ligotera apo 10 apotelesmata
                if(results.size()<10){
                    fewerthan10++;
                }
                //apothikeusi apotelesmaton query
                outfile<<"Query: "<<sequence<<'\n';

                for(int i=0;i<static_cast<int>(results.size());i++){
                    outfile<<"Rank-"<<i+1<<": "<<imageids[results[i]]<<'\n';
                }

                outfile<<"Recall@5: "<<recall5<<'\n';
                outfile<<"Recall@10: "<<recall10<<'\n';
                outfile<<"AP@10: "<<ap10<<'\n';
                outfile<<'\n';
                std::cout<<"Query: "<<sequence
                        <<" - LSH results: "<<results.size()<<'\n';
            }
            //meses times metrikon
            double queries=static_cast<double>(selectedseq.size());

            outfile<<"Mean Recall@5: "<<totalrecall5/queries<<'\n';
            outfile<<"Mean Recall@10: "<<totalrecall10/queries<<'\n';
            outfile<<"mAP@10: "<<totalap10/queries<<'\n';
            outfile<<"Average query time: "<<totaltime/queries<<'\n';
            outfile<<"Average illumination query time: "<<illuminationtime/illuminationqueries<<'\n';
            outfile<<"Average viewpoint query time: "<<viewpointtime/viewpointqueries<<'\n';

            outfile.close();

            if(!outfile){
                throw std::runtime_error("Error writing output file");
            }

            //queries me ligotera apo 10 apotelesmata
            std::cout<<"Queries with fewer than 10 results: "<<fewerthan10<<'\n';
            std::cout<<"LSH results saved: "<<outputpath<<'\n';
        }

        //anazitisi me hypercube
        if(search_method=="-hypercube"){
            //arxeio apotelesmaton hypercube
            std::ofstream outfile(outputpath);
            if(!outfile){
                throw std::runtime_error("Cannot open output file");
            }
            outfile<<"Hypercube\n";

            //kataskevi evretiriou
            HypercubeSearch cube(database,kproj,w,probes,M,static_cast<unsigned int>(seed));

            std::cout<<"Hypercube index built successfully\n";

            //sinolika statistika
            double totaltime=0.0;
            double totalrecall5=0.0;
            double totalrecall10=0.0;
            double totalap10=0.0;
            int fewerthan10=0;
            double illuminationtime=0.0;
            double viewpointtime=0.0;
            int illuminationqueries=0;
            int viewpointqueries=0;

            //anazitisi queries me hypercube
            for(const auto& sequence:selectedseq){
                std::string path=hppath+"/"+sequence+"/1.ppm";
                cv::Mat descriptors=extractSift(path);

                if(descriptors.empty()){
                    throw std::runtime_error("No SIFT descriptors for query: "+sequence);
                }

                cv::Mat query=buildbow(descriptors,centers);

                //metrisi xronou anazitisis
                auto startsearch=std::chrono::steady_clock::now();
                std::vector<int> results=cube.searchtop10(query);
                auto endsearch=std::chrono::steady_clock::now();
                double searchtime=std::chrono::duration<double,std::milli>( endsearch-startsearch ).count();
                totaltime+=searchtime;

                if(sequence.rfind("i_",0)==0){
                    illuminationtime+=searchtime;
                    illuminationqueries++;
                }
                else if(sequence.rfind("v_",0)==0){
                    viewpointtime+=searchtime;
                    viewpointqueries++;
                }

                //ipologismos metrikon
                double recall5=recall(results,imageids,sequence,5);
                double recall10=recall(results,imageids,sequence,10);
                double ap10=averageprecision10(results,imageids,sequence);
                totalrecall5+=recall5;
                totalrecall10+=recall10;
                totalap10+=ap10;

                if(results.size()<10){
                    fewerthan10++;
                }

                //apothikeusi apotelesmaton query
                outfile<<"Query: "<<sequence<<'\n';
                for(int i=0;i<static_cast<int>(results.size());i++){
                    outfile<<"Rank-"<<i+1<<": "<<imageids[results[i]]<<'\n';
                }

                outfile<<"Recall@5: "<<recall5<<'\n';
                outfile<<"Recall@10: "<<recall10<<'\n';
                outfile<<"AP@10: "<<ap10<<'\n';
                outfile<<'\n';

                std::cout<<"Query: "<<sequence<<" - Hypercube results: "<<results.size()<<'\n';
            }

            //meses times metrikon
            double queries=static_cast<double>(selectedseq.size());

            outfile<<"Mean Recall@5: "<<totalrecall5/queries<<'\n';
            outfile<<"Mean Recall@10: "<<totalrecall10/queries<<'\n';
            outfile<<"mAP@10: "<<totalap10/queries<<'\n';
            outfile<<"Average query time: "<<totaltime/queries<<'\n';
            outfile<<"Average illumination query time: "<<illuminationtime/illuminationqueries<<'\n';
            outfile<<"Average viewpoint query time: "<<viewpointtime/viewpointqueries<<'\n';
            outfile.close();

            if(!outfile){
                throw std::runtime_error("Error writing output file");
            }
            std::cout<<"Queries with fewer than 10 results: "<<fewerthan10<<'\n';
            std::cout<<"Hypercube results saved: "<<outputpath<<'\n';
        }

        //anazitisi me IVFFlat
        if(search_method=="-ivfflat"){
            //kataskevi evretiriou
            IVFFlatsearch ivf(database,kclusters,nprobe,static_cast<unsigned int>(seed));

            std::cout<<"IVFFlat index built successfully\n";

            //arxeio apotelesmaton IVFFlat
            std::ofstream outfile(outputpath);
            if(!outfile){
                throw std::runtime_error("Cannot open output file");
            }

            outfile<<"IVFFlat\n";

            //sinolika statistika
            double totaltime=0.0;
            double totalrecall5=0.0;
            double totalrecall10=0.0;
            double totalap10=0.0;
            int fewerthan10=0;
            double illuminationtime=0.0;
            double viewpointtime=0.0;
            int illuminationqueries=0;
            int viewpointqueries=0;

            //anazitisi queries me IVFFlat
            for(const auto& sequence:selectedseq){
                std::string path=hppath+"/"+sequence+"/1.ppm";
                cv::Mat descriptors=extractSift(path);

                if(descriptors.empty()){
                    throw std::runtime_error("No SIFT descriptors for query: "+sequence);
                }

                cv::Mat query=buildbow(descriptors,centers);

                //metrisi xronou anazitisis
                auto startsearch=std::chrono::steady_clock::now();
                std::vector<int> results=ivf.searchtop10(query);
                auto endsearch=std::chrono::steady_clock::now();

                double searchtime=std::chrono::duration<double,std::milli>(endsearch-startsearch).count();
                totaltime+=searchtime;

                if(sequence.rfind("i_",0)==0){
                    illuminationtime+=searchtime;
                    illuminationqueries++;
                }
                else if(sequence.rfind("v_",0)==0){
                    viewpointtime+=searchtime;
                    viewpointqueries++;
                }

                //ipologismos metrikon
                double recall5=recall(results,imageids,sequence,5);
                double recall10=recall(results,imageids,sequence,10);
                double ap10=averageprecision10(results,imageids,sequence);

                totalrecall5+=recall5;
                totalrecall10+=recall10;
                totalap10+=ap10;

                if(results.size()<10){
                    fewerthan10++;
                }

                //apothikeusi apotelesmaton query
                outfile<<"Query: "<<sequence<<'\n';

                for(int i=0;i<static_cast<int>(results.size());i++){
                    outfile<<"Rank-"<<i+1<<": "<<imageids[results[i]]<<'\n';
                }

                outfile<<"Recall@5: "<<recall5<<'\n';
                outfile<<"Recall@10: "<<recall10<<'\n';
                outfile<<"AP@10: "<<ap10<<'\n';
                outfile<<'\n';

                std::cout<<"Query: "<<sequence
                        <<" - IVFFlat results: "<<results.size()<<'\n';
            }
            //meses times metrikon
            double queries=static_cast<double>(selectedseq.size());

            outfile<<"Mean Recall@5: "<<totalrecall5/queries<<'\n';
            outfile<<"Mean Recall@10: "<<totalrecall10/queries<<'\n';
            outfile<<"mAP@10: "<<totalap10/queries<<'\n';
            outfile<<"Average query time: "<<totaltime/queries<<'\n';
            outfile<<"Average illumination query time: "<<illuminationtime/illuminationqueries<<'\n';
            outfile<<"Average viewpoint query time: "<<viewpointtime/viewpointqueries<<'\n';
            outfile.close();

            if(!outfile){
                throw std::runtime_error("Error writing output file");
            }

            std::cout<<"Queries with fewer than 10 results: "<<fewerthan10<<'\n';
            std::cout<<"IVFFlat results saved: "<<outputpath<<'\n';
        }

        //anazitisi me IVFPQ
        if(search_method=="-ivfpq"){
            //kataskevi evretiriou
            IVFPQsearch ivf(database,kclusters,nprobe,M,nbits,static_cast<unsigned int>(seed));

            std::cout<<"IVFPQ index built successfully\n";

            //arxeio apotelesmaton IVFPQ
            std::ofstream outfile(outputpath);
            if(!outfile){
                throw std::runtime_error("Cannot open output file");
            }
            outfile<<"IVFPQ\n";

            //sinolika statistika
            double totaltime=0.0;
            double totalrecall5=0.0;
            double totalrecall10=0.0;
            double totalap10=0.0;
            int fewerthan10=0;
            double illuminationtime=0.0;
            double viewpointtime=0.0;
            int illuminationqueries=0;
            int viewpointqueries=0;

            //anazitisi queries me IVFPQ
            for(const auto& sequence:selectedseq){
                std::string path=hppath+"/"+sequence+"/1.ppm";
                cv::Mat descriptors=extractSift(path);

                if(descriptors.empty()){
                    throw std::runtime_error("No SIFT descriptors for query: "+sequence);
                }
                cv::Mat query=buildbow(descriptors,centers);

                //metrisi xronou anazitisis
                auto startsearch=std::chrono::steady_clock::now();
                std::vector<int> results=ivf.searchtop10(query);
                auto endsearch=std::chrono::steady_clock::now();
                double searchtime=std::chrono::duration<double,std::milli>(endsearch-startsearch).count();
                totaltime+=searchtime;

                if(sequence.rfind("i_",0)==0){
                    illuminationtime+=searchtime;
                    illuminationqueries++;
                }
                else if(sequence.rfind("v_",0)==0){
                    viewpointtime+=searchtime;
                    viewpointqueries++;
                }

                //ipologismos metrikon
                double recall5=recall(results,imageids,sequence,5);
                double recall10=recall(results,imageids,sequence,10);
                double ap10=averageprecision10(results,imageids,sequence);
                totalrecall5+=recall5;
                totalrecall10+=recall10;
                totalap10+=ap10;

                if(results.size()<10){
                    fewerthan10++;
                }
                outfile<<"Query: "<<sequence<<'\n';

                for(int i=0;i<static_cast<int>(results.size());i++){
                    outfile<<"Rank-"<<i+1<<": "<<imageids[results[i]]<<'\n';
                }

                outfile<<"Recall@5: "<<recall5<<'\n';
                outfile<<"Recall@10: "<<recall10<<'\n';
                outfile<<"AP@10: "<<ap10<<'\n';
                outfile<<'\n';
                std::cout<<"Query: "<<sequence<<" - IVFPQ results: "<<results.size()<<'\n';
            }

            //meses times metrikon
            double queries=static_cast<double>(selectedseq.size());

            outfile<<"Mean Recall@5: "<<totalrecall5/queries<<'\n';
            outfile<<"Mean Recall@10: "<<totalrecall10/queries<<'\n';
            outfile<<"mAP@10: "<<totalap10/queries<<'\n';
            outfile<<"Average query time: "<<totaltime/queries<<'\n';
            outfile<<"Average illumination query time: "<<illuminationtime/illuminationqueries<<'\n';
            outfile<<"Average viewpoint query time: "<<viewpointtime/viewpointqueries<<'\n';
            outfile.close();

            if(!outfile){
                throw std::runtime_error("Error writing output file");
            }
            std::cout<<"Queries with fewer than 10 results: "<<fewerthan10<<'\n';
            std::cout<<"IVFPQ results saved: "<<outputpath<<'\n';
        }

    }catch(const std::exception& error){
        std::cerr<<"Error: "<<error.what()<<'\n';
        return 1;
    }

    return 0;
}
