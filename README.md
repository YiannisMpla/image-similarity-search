# Image Similarity Search

An academic team project developed at the Department of
Informatics and Telecommunications, National and Kapodistrian
University of Athens (NKUA).

## Overview

The project focuses on finding visually similar images in large
datasets using different search algorithms and improving the
results through geometric verification.

## Main Features

- SIFT feature extraction
- K-means clustering
- Bag of Visual Words (BoVW)
- Exact Nearest Neighbor Search
- Locality Sensitive Hashing (LSH)
- Hypercube Search
- IVF Flat and IVF Product Quantization
- Geometric verification using RANSAC
- Homography estimation
- Parallel processing
- Performance and accuracy evaluation

## How It Works

The project consists of two main stages:

1. Image Retrieval:
   Images are represented as feature vectors and compared
   using exact and approximate nearest neighbor algorithms.

2. Geometric Verification:
   Candidate images are checked for matching visual features
   and ranked again based on their geometric consistency.

Different algorithms and parameters were evaluated to compare
search accuracy and execution time.

## Datasets

- HPatches
- MIRFlickr

## Technologies

- C++17
- OpenCV
- Linux / Ubuntu
- Git and GitHub
- Make

## Installation

The project runs on Linux or Ubuntu through WSL.

Install the required dependencies:

```bash
sudo apt update
sudo apt install build-essential pkg-config libopencv-dev
```

Build both programs:

```bash
make build/search build/verify
```

## Usage

Download the HPatches and MIRFlickr datasets separately
and adjust the dataset paths to match your local setup.

### Image Retrieval

Example using Exact Search:

```bash
./build/search \
-hp "$HOME/datasets/hpatches/hpatches-sequences-release" \
-mir "$HOME/datasets/mirflickr/mirflickr" \
-split split.txt \
-vocab 256 -S 500 -D 1000 \
-set test -seed 1 \
-exact \
-o results.txt
```

### Geometric Verification

```bash
./build/verify \
-hp "$HOME/datasets/hpatches/hpatches-sequences-release" \
-mir "$HOME/datasets/mirflickr/mirflickr" \
-split split.txt -vocab 256 -S 500 \
-D 1000 -set validation \
-exact -C 50 \
-rho 0.8 -tau 3 -T 2000 \
-p 0.99 -adaptive 1 -seed 1 \
-o verification_results.txt
```

## Evaluation

The search algorithms were evaluated in terms of:

- Recall@5 and Recall@10
- Mean Average Precision (mAP@10)
- Search time
- Performance with increasing database size
- Retrieval accuracy before and after geometric verification

Experiments also examined the effect of illumination
and viewpoint changes on image retrieval.

## Repository Structure

- `src/` - C++ source files
- `include/` - Header files
- `Makefile` - Build configuration
- `split.txt` - Dataset split configuration

## Credits

Developed collaboratively by two undergraduate students
at the National and Kapodistrian University of Athens.

This repository is a portfolio copy of the original
academic team project.
