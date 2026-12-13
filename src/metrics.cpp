#include "metrics.hpp"
#include <algorithm>
#include <stdexcept>

//ipologismos recall stis protes n thesis
double recall(const std::vector<int>& results,
                 const std::vector<std::string>& imageids,
                 const std::string& sequence,int n){
    if(n<=0){
        throw std::runtime_error("Invalid recall N");
    }

    int relevant=0;
    int count=std::min(n,static_cast<int>(results.size()));

    for(int i=0;i<count;i++){
        int index=results[i];

        if(index<0 || index>=static_cast<int>(imageids.size())){
            throw std::runtime_error("Invalid image index");
        }

        for(int j=2;j<=6;j++){
            if(imageids[index]==sequence+"/"+std::to_string(j)){
                relevant++;
                break;
            }
        }
    }

    return relevant/5.0;
}


//ipologismos average precision sta 10 prota apotelesmata
double averageprecision10(const std::vector<int>& results,
                            const std::vector<std::string>& imageids,
                            const std::string& sequence){
    double sum=0.0;
    int relevant=0;
    int count=std::min(10,static_cast<int>(results.size()));

    for(int i=0;i<count;i++){
        int index=results[i];

        if(index<0 || index>=static_cast<int>(imageids.size())){
            throw std::runtime_error("Invalid image index");
        }

        for(int j=2;j<=6;j++){
            if(imageids[index]==sequence+"/"+std::to_string(j)){
                relevant++;
                sum+=static_cast<double>(relevant)/(i+1);
                break;
            }
        }
    }

    return sum/5.0;
}
