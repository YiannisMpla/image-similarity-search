#pragma once

#include <string>
#include <vector>
#include <utility>

//dilosi synartisis anagnosis split
std::vector<std::pair<std::string, std::string>> readsplit(const std::string& path);

//epilogi akolouthiwn ana synolo
std::vector<std::string> filtersequences(
    const std::vector<std::pair<std::string,std::string>>& sequences,
    const std::string& set);
