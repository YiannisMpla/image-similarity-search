#include "ranking.hpp"
#include <algorithm>
#include <numeric>

//epanakatataxi me inliers kai median error
std::vector<int> rerankCandidates(const std::vector<RansacResult>& results){
    std::vector<int> order(results.size());
    std::iota(order.begin(),order.end(),0);

    std::stable_sort(order.begin(),order.end(),[&](int i,int j){
        const auto& a=results[i];
        const auto& b=results[j];

        int inliersA=a.H.empty()?0:static_cast<int>(a.inliers.size());
        int inliersB=b.H.empty()?0:static_cast<int>(b.inliers.size());

        if(inliersA!=inliersB){
            return inliersA>inliersB;
        }

        //apotyximenes omografies kratoun tin arxiki seira
        if(inliersA==0){
            return false;
        }

        return a.medianError<b.medianError;
    });

    return order;
}
