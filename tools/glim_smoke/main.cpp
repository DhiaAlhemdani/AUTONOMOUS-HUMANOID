#include <fstream>
#include <iostream>
#include <glim/util/config.hpp>
#include <glim/util/time_keeper.hpp>
#include <glim/preprocess/cloud_preprocessor.hpp>
#include <glim/odometry/odometry_estimation_base.hpp>
#include <glim/mapping/sub_mapping_base.hpp>
#include <glim/mapping/global_mapping_base.hpp>
int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: glim_smoke CONFIG_DIR XYZ_FLOAT32_FILE\n"; return 1; }
  glim::GlobalConfig::instance(argv[1]);
  auto raw = std::make_shared<glim::RawPoints>();
  raw->stamp = 0.1;
  std::ifstream f(argv[2], std::ios::binary);
  if (!f) { std::cerr << "Cannot read input scan\n"; return 1; }
  float xyz[3];
  while (f.read(reinterpret_cast<char*>(xyz), sizeof(xyz))) {
    raw->points.emplace_back(xyz[0], xyz[1], xyz[2], 1.0);
    raw->times.push_back(0.0);
  }
  glim::TimeKeeper keeper;
  if (!keeper.process(raw)) return 2;
  glim::CloudPreprocessor preprocessor;
  auto frame = preprocessor.preprocess(raw);
  for (auto t : frame->times) if (t != 0.0) return 3;
  auto odom = glim::OdometryEstimationBase::load_module("libodometry_estimation_cpu.so");
  auto sub = glim::SubMappingBase::load_module("libsub_mapping.so");
  auto global = glim::GlobalMappingBase::load_module("libglobal_mapping.so");
  std::cout << "input points=" << raw->size() << " preprocessed=" << frame->size()
            << " cpu_modules=" << bool(odom) << bool(sub) << bool(global) << std::endl;
  return frame->size() >= 10 && odom && sub && global ? 0 : 4;
}
