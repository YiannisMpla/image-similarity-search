#include "verifyargs.hpp"
#include <stdexcept>
#include <string>
#include <cmath>

//metatropi se akeraio
static int readint(const std::string& value){
    size_t pos=0;
    int result=std::stoi(value,&pos);

    if(pos!=value.size()){
        throw std::invalid_argument("Invalid integer: "+value);
    }
    return result;
}

//metatropi se double
static double readdouble(const std::string& value){
    size_t pos=0;
    double result=std::stod(value,&pos);

    if(pos!=value.size() || !std::isfinite(result)){
        throw std::invalid_argument("Invalid double: "+value);
    }
    return result;
}

//anagnosi parametrwn
VerifyArgs parseVerifyArgs(int argc,char* argv[]){
    VerifyArgs args;
    int methods=0;

    for(int i=1;i<argc;i++){
        std::string arg=argv[i];

        //epomeni timi parametron
        auto next=[&](){
            if(i+1>=argc){
                throw std::invalid_argument("Missing value for "+arg);
            }
            return std::string(argv[++i]);
        };

        if(arg=="-hp"){
            args.hp=next();
        }
        else if(arg=="-mir"){
            args.mir=next();
        }
        else if(arg=="-split"){
            args.split=next();
        }
        else if(arg=="-vocab"){
            args.vocab=readint(next());
        }
        else if(arg=="-S"){
            args.S=readint(next());
        }
        else if(arg=="-D"){
            args.D=readint(next());
        }
        else if(arg=="-set"){
            args.set=next();
        }
        else if(arg=="-seed"){
            args.seed=readint(next());
        }
        else if(arg=="-o"){
            args.output=next();
        }
        else if(arg=="-exact" || arg=="-lsh" || arg=="-hypercube" || arg=="-ivfflat" || arg=="-ivfpq"){
            args.method=arg.substr(1);
            methods++;
        }
        else if(arg=="-k"){
            args.k=readint(next());
        }
        else if(arg=="-L"){
            args.L=readint(next());
        }
        else if(arg=="-kproj"){
            args.kproj=readint(next());
        }
        else if(arg=="-w"){
            args.w=readdouble(next());
        }
        else if(arg=="-M"){
            args.M=readint(next());
        }
        else if(arg=="-probes"){
            args.probes=readint(next());
        }
        else if(arg=="-kclusters"){
            args.kclusters=readint(next());
        }
        else if(arg=="-nprobe"){
            args.nprobe=readint(next());
        }
        else if(arg=="-nbits"){
            args.nbits=readint(next());
        }
        else if(arg=="-C"){
            args.C=readint(next());
        }
        else if(arg=="-rho"){
            args.rho=readdouble(next());
        }
        else if(arg=="-tau"){
            args.tau=readdouble(next());
        }
        else if(arg=="-T"){
            args.T=readint(next());
        }
        else if(arg=="-p"){
            args.p=readdouble(next());
        }
        else if(arg=="-adaptive"){
            int value=readint(next());

            if(value!=0 && value!=1){
                throw std::invalid_argument("Invalid adaptive value");
            }
            args.adaptive=(value==1);
        }
        else{
            throw std::invalid_argument("Unknown argument: "+arg);
        }
    }

    //ypoxreotikes parametroi
    if(args.hp.empty() || args.mir.empty() || args.split.empty() || args.output.empty() || args.vocab<=0 || args.S<=0 || args.D<=0 || args.D>25000){
        throw std::invalid_argument("Missing or invalid required parameters");
    }
    if(args.set!="validation" && args.set!="test"){
        throw std::invalid_argument("Invalid dataset set");
    }
    if(methods!=1){
        throw std::invalid_argument("Select exactly one search method");
    }

    //ipoxreotiko kclusters gia IVF
    if((args.method=="ivfflat" || args.method=="ivfpq") &&
       args.kclusters<=0){
        throw std::invalid_argument("Missing or invalid kclusters");
    }

    //proepilogi M analoga me ti methodo
    if(args.M==-1){
        args.M=(args.method=="ivfpq")?64:500;
    }

    //elegxos parametrwn
    if(args.seed<0 || args.C<10 || args.rho<=0 || args.rho>=1 || args.tau<=0 || args.T<=0 || args.p<=0 || args.p>=1 ||
        args.k<=0 || args.L<=0 || args.kproj<=0 || args.w<=0 || args.M<=0 || args.probes<=0 || args.nprobe<=0 || args.nbits<=0){
        throw std::invalid_argument("Invalid parameter values");
    }

    return args;
}