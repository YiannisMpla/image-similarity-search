#ifndef METRICS_HPP
#define METRICS_HPP

#include <vector>
#include <string>

//ypologismos recall gia ta k prota apotelesmata
double recall(const std::vector<int>& results, const std::vector<std::string>& imageids,const std::string& sequence,int n);

//ypologismos average precision gia ena query
double averageprecision10(const std::vector<int>& results, const std::vector<std::string>& imageids, const std::string& sequence);

#endif
