#include "saved.hpp"
#include <fstream>
#include <stdexcept>
#include <filesystem>
#include <cstdint>
#include <utility>

//apothikeusi kentron se binary arxeio
void savecenters(const cv::Mat& centers,const std::string& path){
    if(centers.empty() || centers.type()!=CV_32F){
        throw std::runtime_error("Invalid centers");
    }

    std::ofstream file(path,std::ios::binary);
    if(!file){
        throw std::runtime_error("Cannot open file for writing");
    }

    int rows=centers.rows;
    int cols=centers.cols;
    file.write(reinterpret_cast<const char*>(&rows),sizeof(rows));
    file.write(reinterpret_cast<const char*>(&cols),sizeof(cols));

    for(int i=0;i<rows;i++){
        file.write(reinterpret_cast<const char*>(centers.ptr<float>(i)),
                   cols*sizeof(float));
    }

    if(!file){
        throw std::runtime_error("Error writing centers");
    }
}

//fortosi apo arxeio
cv::Mat loadcenters(const std::string& path){
    std::ifstream file(path,std::ios::binary);
    if(!file){
        throw std::runtime_error("Cannot open file for reading");
    }

    int rows,cols;
    file.read(reinterpret_cast<char*>(&rows),sizeof(rows));
    file.read(reinterpret_cast<char*>(&cols),sizeof(cols));

    if(!file || rows<=0 || cols<=0){
        throw std::runtime_error("Invalid centers file");
    }

    cv::Mat centers(rows,cols,CV_32F);
    for(int i=0;i<rows;i++){
        file.read(reinterpret_cast<char*>(centers.ptr<float>(i)),
                  cols*sizeof(float));
    }

    if(!file){
        throw std::runtime_error("Error reading centers");
    }
    return centers;
}

 //apothikefi dianysmaton kai image ids
 void savedatabase(const cv::Mat& database,const std::vector<std::string>& imageids,const std::string& path){
    if(database.empty() || database.type()!=CV_32F || database.rows!=static_cast<int>(imageids.size())){
        throw std::runtime_error("Invalid database");
    }

    std::ofstream file(path,std::ios::binary);
    if(!file){
        throw std::runtime_error("Cannot open database file for writing");
    }

    int rows=database.rows;
    int cols=database.cols;

    file.write(reinterpret_cast<const char*>(&rows),sizeof(rows));
    file.write(reinterpret_cast<const char*>(&cols),sizeof(cols));

    //apothikefsi dianysmaton
    for(int i=0;i<rows;i++){
        file.write(reinterpret_cast<const char*>(database.ptr<float>(i)),
                cols*sizeof(float));
    }

    //apothikefsi image ids
    for(const auto& id:imageids){
        int length=static_cast<int>(id.size());
        file.write(reinterpret_cast<const char*>(&length),sizeof(length));
        file.write(id.data(),length);
    }

    if(!file){
        throw std::runtime_error("Error writing database");
    }
 }

 //fortosi dianysmaton kai image ids
 void loaddatabase(const std::string& path,cv::Mat& database,std::vector<std::string>& imageids){
    std::ifstream file(path,std::ios::binary);
    if(!file){
        throw std::runtime_error("Cannot open database file for reading");
    }

    int rows,cols;
    file.read(reinterpret_cast<char*>(&rows),sizeof(rows));
    file.read(reinterpret_cast<char*>(&cols),sizeof(cols));

    if(!file || rows<=0 || cols<=0){
        throw std::runtime_error("Invalid database file");
    }

    //elegxos megethous arxeiou prin ti desmeusi mnimis
    auto filesize=std::filesystem::file_size(path);
    auto headerbytes=2*sizeof(int);
    auto rowbytes=static_cast<std::uintmax_t>(cols)*sizeof(float);

    if(filesize<headerbytes ||
    static_cast<std::uintmax_t>(rows)>(filesize-headerbytes)/rowbytes){
        throw std::runtime_error("Invalid database file size");
    }

    cv::Mat loaded(rows,cols,CV_32F);

    //fortosi dianysmaton
    for(int i=0;i<rows;i++){
        file.read(reinterpret_cast<char*>(loaded.ptr<float>(i)),
                cols*sizeof(float));
        if(!file){
            throw std::runtime_error("Error reading database vectors");
        }
    }

    std::vector<std::string> ids;

    //fortosi image ids
    for(int i=0;i<rows;i++){
        int length;
        file.read(reinterpret_cast<char*>(&length),sizeof(length));

        if(!file || length<=0 || length>4096){
            throw std::runtime_error("Invalid image id length");
        }

        std::string id(length,'\0');
        file.read(id.data(),length);

        if(!file){
            throw std::runtime_error("Error reading image ids");
        }

        ids.push_back(id);
    }

    database=loaded;
    imageids=ids;
}

//apothikeusi SIFT se binary arxeio
void savesift(const std::vector<cv::KeyPoint>& keypoints,const cv::Mat& descriptors,const std::string& path){
    int rows=static_cast<int>(keypoints.size());

    if(descriptors.rows!=rows || (rows>0 && (descriptors.type()!=CV_32F || descriptors.cols!=128))){
        throw std::runtime_error("Invalid SIFT features");
    }
    std::ofstream file(path,std::ios::binary);
    if(!file){
        throw std::runtime_error("Cannot open SIFT file for writing");
    }

    //anagnoristiko kai ekdosi
    const char magic[4]={'S','I','F','T'};
    int version=1;

    file.write(magic,sizeof(magic));
    file.write(reinterpret_cast<const char*>(&version),sizeof(version));
    file.write(reinterpret_cast<const char*>(&rows),sizeof(rows));

    //apothikeusi keypoints
    for(const auto& kp:keypoints){
        float values[5]={kp.pt.x,kp.pt.y,kp.size,kp.angle,kp.response};
        int info[2]={kp.octave,kp.class_id};
        file.write(reinterpret_cast<const char*>(values),sizeof(values));
        file.write(reinterpret_cast<const char*>(info),sizeof(info));
    }

    //apothikeusi olon ton descriptors
    for(int i=0;i<rows;i++){
        file.write(reinterpret_cast<const char*>(descriptors.ptr<float>(i)), 128*sizeof(float));
    }

    if(!file){
        throw std::runtime_error("Error writing SIFT features");
    }
}

//fortosi SIFT apo binary arxeio
void loadsift(const std::string& path,std::vector<cv::KeyPoint>& keypoints,cv::Mat& descriptors){
    std::ifstream file(path,std::ios::binary);
    if(!file){
        throw std::runtime_error("Cannot open SIFT file for reading");
    }

    char magic[4];
    int version,rows;

    file.read(magic,sizeof(magic));
    file.read(reinterpret_cast<char*>(&version),sizeof(version));
    file.read(reinterpret_cast<char*>(&rows),sizeof(rows));

    if(!file || std::string(magic,4)!="SIFT" || version!=1 || rows<0){
        throw std::runtime_error("Invalid SIFT file");
    }

    //elegxos megethous arxeiou
    std::uintmax_t expected=sizeof(magic)+sizeof(version)+sizeof(rows)
        +static_cast<std::uintmax_t>(rows)*
        (5*sizeof(float)+2*sizeof(int)+128*sizeof(float));

    if(std::filesystem::file_size(path)!=expected){
        throw std::runtime_error("Invalid SIFT file size");
    }

    std::vector<cv::KeyPoint> loadedpoints;
    loadedpoints.reserve(rows);

    //fortosi keypoints
    for(int i=0;i<rows;i++){
        float values[5];
        int info[2];

        file.read(reinterpret_cast<char*>(values),sizeof(values));
        file.read(reinterpret_cast<char*>(info),sizeof(info));

        if(!file){
            throw std::runtime_error("Error reading SIFT keypoints");
        }

        loadedpoints.emplace_back(values[0],values[1],values[2],values[3],values[4],info[0],info[1]);
    }

    //fortosi descriptors
    cv::Mat loaded(rows,128,CV_32F);

    for(int i=0;i<rows;i++){
        file.read(reinterpret_cast<char*>(loaded.ptr<float>(i)),128*sizeof(float));
    }

    if(!file){
        throw std::runtime_error("Error reading SIFT descriptors");
    }

    keypoints=std::move(loadedpoints);
    descriptors=loaded;
}
