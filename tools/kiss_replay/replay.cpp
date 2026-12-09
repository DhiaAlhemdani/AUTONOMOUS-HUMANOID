// Offline, sequential KISS-ICP runner. No ROS, ground truth, or TF access.
#include <kiss_icp/pipeline/KissICP.hpp>
#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    try {
        if (argc != 5) throw std::runtime_error("Usage: g1_kiss_replay scans.bin poses.csv voxel_size initial_threshold");
        const double voxel = std::stod(argv[3]), threshold = std::stod(argv[4]);
        if (!std::isfinite(voxel) || voxel <= 0 || !std::isfinite(threshold) || threshold <= 0)
            throw std::runtime_error("Voxel size and initial threshold must be finite and positive");
        std::ifstream in(argv[1], std::ios::binary);
        std::ofstream out(argv[2], std::ios::out | std::ios::trunc);
        if (!in || !out) throw std::runtime_error("Cannot open input/output");
        char magic[8]; in.read(magic, 8);
        if (!in || std::memcmp(magic, "G1KISS01", 8)) throw std::runtime_error("Invalid scan file");
        kiss_icp::pipeline::KISSConfig config;
        config.max_range = 10.0; config.min_range = 0.1; config.deskew = false;
        config.voxel_size = voxel; config.initial_threshold = threshold;
        // One thread for reproducible scheduling, explicitly different from the live default.
        config.max_num_threads = 1;
        kiss_icp::pipeline::KissICP pipeline(config);
        out << "stamp_ns,x,y,z,qw,qx,qy,qz\n" << std::setprecision(17);
        int64_t last = 0; uint64_t scans = 0;
        while (in.peek() != EOF) {
            int64_t stamp; uint32_t count;
            in.read(reinterpret_cast<char *>(&stamp), sizeof stamp);
            in.read(reinterpret_cast<char *>(&count), sizeof count);
            if (!in || stamp <= last || count > 200000) throw std::runtime_error("Invalid scan header");
            std::vector<Eigen::Vector3d> points; points.reserve(count);
            for (uint32_t i = 0; i < count; ++i) {
                float xyz[3]; in.read(reinterpret_cast<char *>(xyz), sizeof xyz);
                if (!in || !std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]))
                    throw std::runtime_error("Invalid or truncated scan points");
                points.emplace_back(xyz[0], xyz[1], xyz[2]);
            }
            pipeline.RegisterFrame(points, {});
            const auto &pose = pipeline.pose();
            const auto &p = pose.translation(); const auto &q = pose.unit_quaternion();
            if (!p.allFinite() || !q.coeffs().allFinite()) throw std::runtime_error("KISS returned a non-finite pose");
            out << stamp << ',' << p.x() << ',' << p.y() << ',' << p.z() << ',' << q.w() << ',' << q.x() << ',' << q.y() << ',' << q.z() << '\n';
            if (!out) throw std::runtime_error("Failed to write poses");
            last = stamp; ++scans;
            if (scans % 100 == 0) {
                std::cout << "Replay processed " << scans << " scans, last stamp_ns="
                          << stamp << std::endl;
            }
        }
        if (!scans) throw std::runtime_error("No scans");
        out.close(); if (!out) throw std::runtime_error("Failed to close poses");
        std::cout << "Processed " << scans << " scans\n";
        return 0;
    } catch (const std::exception &ex) {
        std::cerr << "KISS replay failed: " << ex.what() << '\n'; return 1;
    }
}
