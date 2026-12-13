#include "dataset.hpp"
#include <fstream>
#include <stdexcept>

//anagnosi split.txt
std::vector<std::pair<std::string,std::string>> readsplit(const std::string& path){
    std::ifstream file(path);

    //elegxos anoigmatos arxeiou
    if(!file){
        throw std::runtime_error("Cannot open split file");
    }

    std::vector<std::pair<std::string,std::string>> sequences;
    std::string sequence,set;

    //anagnosi kai apothikeusi akolouthion
    while(file >> sequence >> set){
        sequences.emplace_back(sequence,set);
    }

    return sequences;
}

//epilogi akolouthion ana synolo
std::vector<std::string> filtersequences(
    const std::vector<std::pair<std::string,std::string>>& sequences,
    const std::string& set){

    std::vector<std::string> selectedseq;

    for(const auto& sequence:sequences){
        if(sequence.second==set){
            selectedseq.push_back(sequence.first);
        }
    }

    return selectedseq;
}
