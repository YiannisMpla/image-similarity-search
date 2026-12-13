#pragma once
#include <string>

//parametroi verify
struct VerifyArgs{
    std::string hp,mir,split,set,output,method;

    int vocab=0,S=0,D=0,seed=1;

    int k=4, L=5;
    int kproj=10, M=-1, probes=10;
    int kclusters=0, nprobe=2, nbits=8;

    double w=0.05;

    int C=50;
    double rho=0.8;
    double tau=3.0;
    int T=2000;
    double p=0.99;
    bool adaptive=true;
};

VerifyArgs parseVerifyArgs(int argc,char* argv[]);