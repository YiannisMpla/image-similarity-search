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

## Project Type

University team project (2026).

This repository presents the project as part of my portfolio.
