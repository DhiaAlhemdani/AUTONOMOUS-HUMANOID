// Standalone test against the pinned, patched KISS C++ core (no ROS required).
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "kiss_icp/pipeline/KissICP.hpp"

static void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

int main() {
    using namespace kiss_icp::pipeline;
    KISSConfig config;
    config.max_range = 20.0;
    config.min_range = 0.1;
    config.voxel_size = 0.2;
    config.max_num_threads = 1;
    config.deskew = false;
    config.max_num_iterations = 80;
    auto diagnostic_config = config;
    diagnostic_config.registration_diagnostics = true;
    KissICP normal(config), instrumented(diagnostic_config);
    std::mt19937 gen(13);
    std::uniform_real_distribution<double> xy(-3.0, 3.0), z(-1.0, 2.0);
    std::vector<Eigen::Vector3d> environment;
    for (int i = 0; i < 1800; ++i) environment.emplace_back(xy(gen), xy(gen), z(gen));
    for (int step = 0; step < 12; ++step) {
        std::vector<Eigen::Vector3d> scan;
        for (const auto &p : environment) scan.push_back(p - Eigen::Vector3d(0.015 * step, 0., 0.));
        normal.RegisterFrame(scan, {});
        instrumented.RegisterFrame(scan, {});
        const auto delta = normal.pose().inverse() * instrumented.pose();
        require(delta.log().norm() < 1e-9, "instrumentation changed the estimated pose");
        const auto &d = instrumented.registration_diagnostics();
        require(d.source_points > 0, "source count missing");
        if (step == 0) {
            require(d.map_empty && d.iterations == 0, "bootstrap must report empty map and zero iterations");
            require(std::isnan(d.initial.rmse_m), "bootstrap residual must be unavailable");
            std::cout << "BOOTSTRAP " << kiss_icp::RegistrationDiagnosticsJson(d, 7, 123, scan.size()) << "\n";
        } else {
            require(!d.map_empty && d.iterations > 0, "registration did not run");
            require(d.initial.correspondences > 0 && d.last.correspondences > 0, "missing correspondences");
            require(d.initial.correspondences <= d.source_points && d.last.correspondences <= d.source_points,
                    "invalid correspondence count");
            require(std::isfinite(d.initial.rmse_m) && std::isfinite(d.last.rmse_m), "residual not finite");
            require(std::isfinite(d.last.normalized_hessian_min_eigenvalue), "missing Hessian spectrum");
            require(d.max_correspondence_distance_m > 0, "missing correspondence radius");
            if (step == 1) std::cout << "REGISTERED " << kiss_icp::RegistrationDiagnosticsJson(d, 8, 456, scan.size()) << "\n";
        }
    }
    // Empty source against a non-empty map must not invent residuals or eigenvalues.
    kiss_icp::VoxelHashMap map(0.2, 20., 20);
    map.AddPoints(environment);
    kiss_icp::Registration registration(3, 0.0001, 1);
    kiss_icp::RegistrationDiagnostics empty;
    registration.AlignPointsToMap({}, map, Sophus::SE3d(), 0.5, 1.0, &empty);
    require(!empty.map_empty && empty.source_points == 0, "empty scan misreported");
    require(empty.initial.correspondences == 0 && std::isnan(empty.initial.rmse_m), "empty residual invented");
    require(std::isnan(empty.initial.normalized_hessian_min_eigenvalue), "empty spectrum invented");
    std::cout << "KISS registration telemetry: bootstrap, residuals, spectrum and pose equivalence passed\n";
}
