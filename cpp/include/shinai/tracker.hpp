// shinai/tracker.hpp - C++ port of the Python shinai tracker.
//
//   camera -> ArUco tags -> body poses (stereo triangulation + Kabsch + LM in both eyes, or mono PnP)
//          -> world frame (calibration rig) -> Kalman filter -> SwordPose stream -> your callback
//
// Usage (see src/main.cpp):
//   shinai::Tracker tr(shinai::Model::load("config/model.yaml"),
//                      shinai::Calibration::load("../calibration/stereo.yaml"));
//   tr.setWorld("auto", "../calibration/world.json");
//   shinai::Source src = shinai::Source::open("sbs:2", {3200, 1200});
//   tr.run(src, [](const std::vector<shinai::SwordPose>& poses) { /* send them anywhere */ });
//
// Same conventions as the Python code: metres, camera-1 frame x2 = R x1 + T, world z up,
// point 1 = base cube centre, point 2 = tip cube centre, spine = +y of the sword (smallest tag ids).
#pragma once

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

namespace shinai {

using Corners = std::array<cv::Point3d, 4>;      // TL, TR, BR, BL as printed (body frame, metres)
using Detections = std::map<int, std::array<cv::Point2d, 4>>;

struct Body {
    std::string name;
    std::map<int, Corners> tags;
    bool has(int id) const { return tags.count(id) > 0; }
};

struct Sword {
    std::string name, side;
    double length = 0.88;          // base cube centre -> tip cube centre, metres
    Body base, tip;
};

struct Model {
    std::string dictionary = "DICT_ARUCO_ORIGINAL";
    std::vector<Sword> swords;
    std::vector<Body> rigs;        // world calibration rigs
    // Written by `python -m shinai export-model` (OpenCV FileStorage YAML).
    static Model load(const std::string& path);
};

struct Calibration {
    bool stereo = false;
    cv::Matx33d K[2];
    cv::Mat D[2];
    cv::Size size;
    cv::Matx33d R = cv::Matx33d::eye();
    cv::Vec3d T;
    cv::Matx44d T21 = cv::Matx44d::eye();     // camera-1 -> camera-2
    cv::Mat R1, R2, P1, P2;                   // rectification
    // stereo.yaml from stereo_calibrate.py --yaml, or calibration.yaml from calibrate.py --yaml.
    static Calibration load(const std::string& path);
};

struct PoseResult {
    cv::Matx44d T;                 // T_cam1_body
    std::string mode;              // stereo | mono | mono2
    int n_tags = 0;
    double rms_px = 0;
};

// One stream message: (head, p1, p2, v1, v2).
struct SwordPose {
    // head
    double t = 0;
    long frame = 0;
    std::string sword, side, source = "lost", frame_id = "camera1";
    bool valid = false, base_seen = false, tip_seen = false;
    int n_tags = 0;
    double rms_px = 0;
    cv::Vec3d spine{0, 1, 0};
    // points and velocities (metres, m/s, world frame)
    cv::Vec3d p1, p2, v1, v2;
    std::string toJson() const;    // identical to the Python stream format
};

using PoseCallback = std::function<void(const std::vector<SwordPose>&)>;

class PointKF {
public:
    explicit PointKF(double q = 200.0, double gate = 25.0, double maxCoast = 0.25) : q_(q), gate_(gate), maxCoast_(maxCoast) {}
    void update(const cv::Vec3d& z, double t, double sigma);
    void predict(double t);
    bool ok() const { return init_; }
    bool stale(double t) const { return !init_ || t - tMeas_ > maxCoast_; }
    cv::Vec3d pos() const { return {x_(0), x_(1), x_(2)}; }
    cv::Vec3d vel() const { return {x_(3), x_(4), x_(5)}; }

private:
    void reset(const cv::Vec3d& z, double t, double sigma);
    double q_, gate_, maxCoast_;
    bool init_ = false;
    cv::Vec<double, 6> x_;
    cv::Matx<double, 6, 6> P_;
    double t_ = 0, tMeas_ = 0;
    int misses_ = 0;
};

// Frame source: "sbs:N", "dual:A,B", "mono:N", "video:PATH[,sbs]".
class Source {
public:
    static Source open(const std::string& spec, cv::Size size = {}, int fps = 0);
    bool read(cv::Mat& left, cv::Mat& right, double& t);
    bool live() const { return live_; }

private:
    std::string kind_;
    bool live_ = true, sbs_ = false;
    std::vector<std::shared_ptr<cv::VideoCapture>> caps_;
    double fps_ = 30;
    long n_ = 0;
};

// Pose of one body in the camera-1 frame. prev: previous pose (resolves single-tag IPPE ambiguity).
std::optional<PoseResult> estimatePose(const Body& body, const Detections& d1, const Detections& d2,
                                       const Calibration& cal, const std::optional<cv::Matx44d>& prev = std::nullopt,
                                       double maxErrPx = 4.0);

class Tracker {
public:
    Tracker(Model model, Calibration cal, double q = 200.0);
    // "camera" (upright camera frame, z up), "camera_raw" (OpenCV camera axes), "auto" (upright camera frame
    // until a calibration rig is seen, then lock onto it and save to savePath), or a world.json path.
    void setWorld(const std::string& spec, const std::string& savePath = "");
    std::vector<SwordPose> process(const cv::Mat& left, const cv::Mat& right, double t);
    cv::Mat draw(const cv::Mat& left, const cv::Mat& right) const;
    // Runs until the source ends (or the callback returns via stop()).
    void run(Source& src, const PoseCallback& cb, bool show = false);
    void stop() { stop_ = true; }
    double fps() const { return fps_; }
    const std::string& worldName() const { return worldName_; }

private:
    struct Track {
        PointKF kf1, kf2;
        std::optional<cv::Matx44d> prevBase, prevTip;
        cv::Vec3d spine{0, 1, 0};
        bool hasSpine = false;
        double spineT = 0;
        SwordPose last;
    };
    Detections detect(const cv::Mat& img) const;
    cv::Vec3d toWorld(const cv::Vec3d& p) const;
    cv::Vec3d dirToWorld(const cv::Vec3d& d) const;

    Model model_;
    Calibration cal_;
    std::vector<Track> tracks_;
    // until a rig is found: upright camera frame (x right, y forward, z up), like the Python tracker
    cv::Matx44d Tw_ = cv::Matx44d(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1);
    std::string worldName_ = "camera_upright", worldSave_;
    bool worldLocked_ = true;
    std::vector<cv::Matx44d> worldAcc_;
    long frame_ = 0;
    double fps_ = 0, tPrev_ = -1;
    bool stop_ = false;
    Detections lastD1_, lastD2_;
    std::map<std::string, PoseResult> lastPoses_;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace shinai
