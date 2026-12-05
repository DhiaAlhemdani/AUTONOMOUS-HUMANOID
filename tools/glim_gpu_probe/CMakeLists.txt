cmake_minimum_required(VERSION 3.22)
project(g1_glim_gpu_probe LANGUAGES CXX CUDA)
add_executable(g1_glim_gpu_probe main.cu)
set_target_properties(g1_glim_gpu_probe PROPERTIES CUDA_STANDARD 17)
