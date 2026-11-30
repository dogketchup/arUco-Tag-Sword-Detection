// shinai/tracker.cpp - see tracker.hpp. Mirrors shinai/pose.py, kalman.py and tracker.py.
#include "shinai/tracker.hpp"

#include <chrono>
#include <future>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#if (CV_VERSION_MAJOR > 4) || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 7)
#include <opencv2/objdetect/aruco_detector.hpp>
#define SHINAI_NEW_ARUCO 1
#else
#include <opencv2/aruco.hpp>
#define SHINAI_NEW_ARUCO 0
#endif

namespace shinai {

namespace {

constexpr double kStereoSigma = 0.003, kMonoSigma = 0.012, kExtrapSigma = 0.03;

double now() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

cv::Matx44d makeT(const cv::Matx33d& R, const cv::Vec3d& t) {
    cv::Matx44d T = cv::Matx44d::eye();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) T(i, j) = R(i, j);
        T(i, 3) = t[i];
    }
    return T;
}
cv::Matx33d rotOf(const cv::Matx44d& T) { return T.get_minor<3, 3>(0, 0); }
cv::Vec3d transOf(const cv::Matx44d& T) { return {T(0, 3), T(1, 3), T(2, 3)}; }
cv::Matx44d fromRt(const cv::Vec3d& r, const cv::Vec3d& t) {
    cv::Matx33d R;
    cv::Rodrigues(r, R);
    return makeT(R, t);
}
void toRt(const cv::Matx44d& T, cv::Vec3d& r, cv::Vec3d& t) {
    cv::Rodrigues(rotOf(T), r);
    t = transOf(T);
}
cv::Vec3d apply(const cv::Matx44d& T, const cv::Vec3d& p) {
    return rotOf(T) * p + transOf(T);
}
double rotAngle(const cv::Matx33d& A, const cv::Matx33d& B) {
    double c = (cv::trace(A.t() * B) - 1) / 2;
    return std::acos(std::max(-1.0, std::min(1.0, c)));
}

int dictId(const std::string& name) {
    static const std::map<std::string, int> m = {
        {"DICT_ARUCO_ORIGINAL", 16}, {"DICT_4X4_50", 0}, {"DICT_4X4_100", 1}, {"DICT_4X4_250", 2}, {"DICT_4X4_1000", 3},
        {"DICT_5X5_50", 4}, {"DICT_5X5_100", 5}, {"DICT_5X5_250", 6}, {"DICT_5X5_1000", 7},
        {"DICT_6X6_50", 8}, {"DICT_6X6_100", 9}, {"DICT_6X6_250", 10}, {"DICT_6X6_1000", 11}};
    auto it = m.find(name);
    if (it == m.end()) throw std::runtime_error("unknown dictionary " + name);
    return it->second;
}

Body readBody(const std::string& name, const cv::Mat& ids, const cv::Mat& corners) {
    Body b;
    b.name = name;
    for (int i = 0; i < ids.rows; ++i) {
        Corners c;
        for (int k = 0; k < 4; ++k)
            c[k] = {corners.at<double>(4 * i + k, 0), corners.at<double>(4 * i + k, 1), corners.at<double>(4 * i + k, 2)};
        b.tags[ids.at<int>(i, 0)] = c;
    }
    return b;
}

// --- one view of a body: which camera, model points, image points
struct View {
    int cam;
    std::vector<cv::Point3d> X;
    std::vector<cv::Point2d> x;
};

// Residuals (proj - obs, x/y interleaved) and their analytic Jacobian d res / d (r, t) (n x 6), as in
// shinai/pose.py _residuals_jac: projectPoints gives d proj / d (rvec, tvec) of each camera's pose; camera 2's
// pose is T21 * T, so its rotation is chained through r2 = log(R21 exp(r)) with the Rodrigues Jacobians, and
// d t2 / d t = R21.
std::vector<double> residualsJac(const cv::Vec<double, 6>& p, const std::vector<View>& views, const Calibration& cal,
                                 cv::Mat& J) {
    cv::Vec3d r(p[0], p[1], p[2]), t(p[3], p[4], p[5]);
    cv::Mat R, Jr;                                        // Jr: 3 x 9, row k = d vec(R) / d r_k (row-major vec)
    cv::Rodrigues(cv::Mat(r), R, Jr);
    std::vector<double> res;
    std::vector<cv::Mat> blocks;
    for (const auto& v : views) {
        cv::Vec3d rv = r, tv = t;
        cv::Mat M, Rt;                                    // chain factors for camera 2
        if (v.cam != 0) {
            cv::Mat R21(rotOf(cal.T21)), Jl;              // Jl: 9 x 3 = d rv / d vec(R21 R)
            cv::Mat Rc = R21 * R;
            cv::Rodrigues(Rc, rv, Jl);
            tv = rotOf(cal.T21) * t + transOf(cal.T21);
            M.create(3, 3, CV_64F);
            for (int k = 0; k < 3; ++k) {
                cv::Mat dR = R21 * Jr.row(k).reshape(1, 3);
                cv::Mat col = Jl.t() * dR.reshape(1, 9);
                col.copyTo(M.col(k));
            }
            Rt = R21;
        }
        std::vector<cv::Point2d> proj;
        cv::Mat Jp;                                       // 2N x (10 + ndist): rvec, tvec, f, c, dist
        cv::projectPoints(v.X, rv, tv, cal.K[v.cam], cal.D[v.cam], proj, Jp);
        cv::Mat Jrv = Jp.colRange(0, 3), Jtv = Jp.colRange(3, 6);
        cv::Mat B(Jp.rows, 6, CV_64F);
        if (v.cam != 0) {
            cv::Mat(Jrv * M).copyTo(B.colRange(0, 3));
            cv::Mat(Jtv * Rt).copyTo(B.colRange(3, 6));
        } else {
            Jrv.copyTo(B.colRange(0, 3));
            Jtv.copyTo(B.colRange(3, 6));
        }
        blocks.push_back(B);
        for (size_t i = 0; i < proj.size(); ++i) {
            res.push_back(proj[i].x - v.x[i].x);
            res.push_back(proj[i].y - v.x[i].y);
        }
    }
    cv::vconcat(blocks, J);
    return res;
}

double sq(const std::vector<double>& r) {
    double s = 0;
    for (double v : r) s += v * v;
    return s;
}

// Levenberg-Marquardt over (rvec, t) on the reprojection error in every view, with the analytic Jacobian
// (one projection per view per evaluation).
cv::Matx44d refine(const cv::Matx44d& T0, const std::vector<View>& views, const Calibration& cal, double& rms) {
    cv::Vec3d r, t;
    toRt(T0, r, t);
    cv::Vec<double, 6> p(r[0], r[1], r[2], t[0], t[1], t[2]);
    cv::Mat J;
    auto res = residualsJac(p, views, cal, J);
    double cost = sq(res), lam = 1e-3;
    const int n = static_cast<int>(res.size());
    for (int it = 0; it < 12; ++it) {
        cv::Mat A = J.t() * J, g = J.t() * cv::Mat(res);
        cv::Mat dp;
        bool improved = false;
        while (lam < 1e6) {
            cv::Mat Al = A.clone();
            for (int k = 0; k < 6; ++k) Al.at<double>(k, k) += lam * (A.at<double>(k, k) + 1e-9);
            if (!cv::solve(Al, -g, dp, cv::DECOMP_CHOLESKY)) break;
            auto q = p;
            for (int k = 0; k < 6; ++k) q[k] += dp.at<double>(k);
            cv::Mat J2;
            auto r2 = residualsJac(q, views, cal, J2);
            double c2 = sq(r2);
            if (c2 < cost) {
                p = q, res = r2, J = J2, cost = c2, lam = std::max(lam / 3, 1e-7), improved = true;
                break;
            }
            lam *= 4;
        }
        if (!improved || cv::norm(dp) < 1e-8) break;
    }
    rms = std::sqrt(cost / (n / 2.0));
    return fromRt({p[0], p[1], p[2]}, {p[3], p[4], p[5]});
}

// R, t minimising |R a_i + t - b_i|^2
cv::Matx44d kabsch(const std::vector<cv::Point3d>& A, const std::vector<cv::Point3d>& B) {
    cv::Vec3d ca, cb;
    for (size_t i = 0; i < A.size(); ++i) ca += cv::Vec3d(A[i]), cb += cv::Vec3d(B[i]);
    ca /= double(A.size()), cb /= double(B.size());
    cv::Matx33d H = cv::Matx33d::zeros();
    for (size_t i = 0; i < A.size(); ++i) H += (cv::Vec3d(A[i]) - ca) * (cv::Vec3d(B[i]) - cb).t();
    cv::SVD svd(cv::Mat(H), cv::SVD::FULL_UV);
    cv::Mat U = svd.u, Vt = svd.vt;
    double d = cv::determinant(Vt.t() * U.t()) < 0 ? -1 : 1;
    cv::Mat Dg = cv::Mat::eye(3, 3, CV_64F);
    Dg.at<double>(2, 2) = d;
    cv::Matx33d R(cv::Mat(Vt.t() * Dg * U.t()));
    return makeT(R, cb - R * ca);
}

std::vector<cv::Point3d> triangulate(const Calibration& cal, const std::vector<cv::Point2d>& p1,
                                     const std::vector<cv::Point2d>& p2) {
    std::vector<cv::Point2d> u1, u2;
    cv::undistortPoints(p1, u1, cal.K[0], cal.D[0], cal.R1, cal.P1);
    cv::undistortPoints(p2, u2, cal.K[1], cal.D[1], cal.R2, cal.P2);
    cv::Mat X;
    cv::triangulatePoints(cal.P1, cal.P2, u1, u2, X);
    X.convertTo(X, CV_64F);
    cv::Matx33d R1(cal.R1);
    std::vector<cv::Point3d> out;
    for (int i = 0; i < X.cols; ++i) {
        double w = X.at<double>(3, i);
        cv::Vec3d xr(X.at<double>(0, i) / w, X.at<double>(1, i) / w, X.at<double>(2, i) / w);
        out.emplace_back(R1.t() * xr);       // rectified -> camera 1
    }
    return out;
}

std::optional<cv::Matx44d> pnp(const Body& body, const Detections& obs, const cv::Matx33d& K, const cv::Mat& D,
                               const std::optional<cv::Matx44d>& prev) {
    std::vector<cv::Point3d> X;
    std::vector<cv::Point2d> x;
    for (const auto& [id, c] : obs)
        for (int k = 0; k < 4; ++k) X.push_back(body.tags.at(id)[k]), x.push_back(c[k]);
    if (obs.size() == 1) {
        std::vector<cv::Mat> rv, tv;
        cv::solvePnPGeneric(X, x, K, D, rv, tv, false, cv::SOLVEPNP_IPPE);
        if (rv.empty()) return std::nullopt;
        std::vector<cv::Matx44d> c;
        for (size_t i = 0; i < rv.size(); ++i) c.push_back(fromRt(cv::Vec3d(rv[i]), cv::Vec3d(tv[i])));
        if (prev && c.size() == 2)
            return rotAngle(rotOf(*prev), rotOf(c[0])) <= rotAngle(rotOf(*prev), rotOf(c[1])) ? c[0] : c[1];
        return c[0];
    }
    cv::Vec3d r, t;
    if (!cv::solvePnP(X, x, K, D, r, t, false, cv::SOLVEPNP_SQPNP)) return std::nullopt;
    return fromRt(r, t);
}

double tagError(const Body& body, int id, const std::array<cv::Point2d, 4>& c, const cv::Matx44d& Tc,
                const cv::Matx33d& K, const cv::Mat& D) {
    cv::Vec3d rv, tv;
    toRt(Tc, rv, tv);
    std::vector<cv::Point3d> X(body.tags.at(id).begin(), body.tags.at(id).end());
    std::vector<cv::Point2d> proj;
    cv::projectPoints(X, rv, tv, K, D, proj);
    double e = 0;
    for (int k = 0; k < 4; ++k) e += cv::norm(proj[k] - c[k]);
    return e / 4;
}

std::string vec(const cv::Vec3d& v, int prec = 5) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(prec) << "[" << v[0] << "," << v[1] << "," << v[2] << "]";
    return s.str();
}

}  // namespace

// ----------------------------------------------------------------------------------- loading
Model Model::load(const std::string& path) {
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) throw std::runtime_error("cannot open model " + path + " (python -m shinai export-model)");
    Model m;
    fs["dictionary"] >> m.dictionary;
    for (const auto& n : fs["swords"]) {
        Sword s;
        n["name"] >> s.name;
        n["side"] >> s.side;
        n["length"] >> s.length;
        cv::Mat bi, bc, ti, tc;
        n["base_ids"] >> bi;
        n["base_corners"] >> bc;
        n["tip_ids"] >> ti;
        n["tip_corners"] >> tc;
        s.base = readBody(s.name + "/base", bi, bc);
        s.tip = readBody(s.name + "/tip", ti, tc);
        m.swords.push_back(s);
    }
    for (const auto& n : fs["rigs"]) {
        std::string name;
        cv::Mat ids, c;
        n["name"] >> name;
        n["ids"] >> ids;
        n["corners"] >> c;
        m.rigs.push_back(readBody(name, ids, c));
    }
    return m;
}

Calibration Calibration::load(const std::string& path) {
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) throw std::runtime_error("cannot open calibration " + path);
    Calibration c;
    int w = 0, h = 0;
    fs["image_width"] >> w;
    fs["image_height"] >> h;
    c.size = {w, h};
    cv::Mat K;
    if (!fs["K1"].empty()) {
        c.stereo = true;
        cv::Mat K1, K2, R, T;
        fs["K1"] >> K1;
        fs["K2"] >> K2;
        fs["D1"] >> c.D[0];
        fs["D2"] >> c.D[1];
        fs["R"] >> R;
        fs["T"] >> T;
        c.K[0] = cv::Matx33d(K1);
        c.K[1] = cv::Matx33d(K2);
        c.R = cv::Matx33d(R);
        c.T = cv::Vec3d(T.reshape(1, 3));
        c.T21 = makeT(c.R, c.T);
        fs["R1"] >> c.R1;
        fs["R2"] >> c.R2;
        fs["P1"] >> c.P1;
        fs["P2"] >> c.P2;
        if (c.P1.empty()) {
            cv::Mat Q;
            cv::stereoRectify(K1, c.D[0], K2, c.D[1], c.size, R, T, c.R1, c.R2, c.P1, c.P2, Q);
        }
    } else {
        fs["camera_matrix"] >> K;
        fs["distortion_coefficients"] >> c.D[0];
        c.K[0] = cv::Matx33d(K);
    }
    return c;
}

std::string SwordPose::toJson() const {
    std::ostringstream s;
    s << std::setprecision(17) << "{\"head\":{\"t\":" << t << std::setprecision(6) << ",\"frame\":" << frame
      << ",\"sword\":\"" << sword << "\",\"side\":\"" << side << "\",\"valid\":" << (valid ? "true" : "false")
      << ",\"source\":\"" << source << "\",\"base_seen\":" << (base_seen ? "true" : "false")
      << ",\"tip_seen\":" << (tip_seen ? "true" : "false") << ",\"n_tags\":" << n_tags
      << ",\"rms_px\":" << rms_px << ",\"spine\":" << vec(spine) << ",\"frame_id\":\"" << frame_id << "\"},"
      << "\"p1\":" << vec(p1) << ",\"p2\":" << vec(p2) << ",\"v1\":" << vec(v1, 4) << ",\"v2\":" << vec(v2, 4) << "}";
    return s.str();
}

// ----------------------------------------------------------------------------------- pose
std::optional<PoseResult> estimatePose(const Body& body, const Detections& d1, const Detections& d2,
                                       const Calibration& cal, const std::optional<cv::Matx44d>& prev, double maxErrPx) {
    Detections o1, o2;
    for (const auto& [id, c] : d1)
        if (body.has(id) && cv::norm(c[0] - c[2]) >= 8) o1[id] = c;
    if (cal.stereo)
        for (const auto& [id, c] : d2)
            if (body.has(id) && cv::norm(c[0] - c[2]) >= 8) o2[id] = c;
    if (o1.empty() && o2.empty()) return std::nullopt;
    cv::Matx44d T;
    double rms = 0, worst = 0;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<int> shared;
        for (const auto& [id, c] : o1)
            if (o2.count(id)) shared.push_back(id);
        bool have = false;
        if (!shared.empty()) {
            std::vector<cv::Point2d> p1, p2;
            std::vector<cv::Point3d> M;
            for (int id : shared)
                for (int k = 0; k < 4; ++k) p1.push_back(o1[id][k]), p2.push_back(o2[id][k]), M.push_back(body.tags.at(id)[k]);
            auto Xc = triangulate(cal, p1, p2);
            bool front = true;
            for (const auto& p : Xc) front = front && p.z > 0;
            if (front) T = kabsch(M, Xc), have = true;
        }
        if (!have) {
            std::optional<cv::Matx44d> r;
            if (!o1.empty()) {
                r = pnp(body, o1, cal.K[0], cal.D[0], prev);
            } else {
                std::optional<cv::Matx44d> prev2;
                if (prev) prev2 = cal.T21 * *prev;
                auto r2 = pnp(body, o2, cal.K[1], cal.D[1], prev2);
                if (r2) r = cal.T21.inv() * *r2;
            }
            if (!r) return std::nullopt;
            T = *r;
        }
        std::vector<View> views;
        for (int cam = 0; cam < 2; ++cam) {
            const auto& o = cam == 0 ? o1 : o2;
            if (o.empty()) continue;
            View v{cam, {}, {}};
            for (const auto& [id, c] : o)
                for (int k = 0; k < 4; ++k) v.X.push_back(body.tags.at(id)[k]), v.x.push_back(c[k]);
            views.push_back(v);
        }
        T = refine(T, views, cal, rms);
        if (T(2, 3) <= 0) return std::nullopt;
        worst = 0;
        int wid = -1, wcam = 0;
        for (int cam = 0; cam < 2; ++cam) {
            const auto& o = cam == 0 ? o1 : o2;
            cv::Matx44d Tc = cam == 0 ? T : cal.T21 * T;
            for (const auto& [id, c] : o) {
                double e = tagError(body, id, c, Tc, cal.K[cam], cal.D[cam]);
                if (e > worst) worst = e, wid = id, wcam = cam;
            }
        }
        if (worst <= maxErrPx || o1.size() + o2.size() <= 1) break;
        (wcam == 0 ? o1 : o2).erase(wid);
        if (o1.empty() && o2.empty()) return std::nullopt;
    }
    if (worst > 3 * maxErrPx) return std::nullopt;
    // Planar ambiguity: every seen tag on ONE face -> a mirrored pose can fit almost as well. Refine both
    // IPPE solutions in both eyes; among those that fit about as well, keep the one nearest the previous pose.
    if (prev) {
        std::vector<cv::Point3d> P;
        for (const auto* o : {&o1, &o2})
            for (const auto& [id, c] : *o)
                for (const auto& q : body.tags.at(id)) P.push_back(q);
        cv::Mat Pm = cv::Mat(P).reshape(1).clone();
        cv::Mat mean;
        cv::reduce(Pm, mean, 0, cv::REDUCE_AVG);
        cv::Mat w;
        cv::SVD::compute(Pm - cv::repeat(mean, Pm.rows, 1), w);
        if (w.at<double>(2) / std::sqrt(double(P.size())) < 1e-4) {
            std::vector<View> views;
            for (int cam = 0; cam < 2; ++cam) {
                const auto& o = cam == 0 ? o1 : o2;
                if (o.empty()) continue;
                View v{cam, {}, {}};
                for (const auto& [id, c] : o)
                    for (int k = 0; k < 4; ++k) v.X.push_back(body.tags.at(id)[k]), v.x.push_back(c[k]);
                views.push_back(v);
            }
            std::vector<std::pair<double, cv::Matx44d>> cands = {{rms, T}};
            const View& v0 = views[0];
            std::vector<cv::Mat> rv, tv;
            try {
                cv::solvePnPGeneric(v0.X, v0.x, cal.K[v0.cam], cal.D[v0.cam], rv, tv, false, cv::SOLVEPNP_IPPE);
            } catch (const cv::Exception&) {
                rv.clear();
            }
            for (size_t i = 0; i < rv.size(); ++i) {
                cv::Matx44d Tc = fromRt(cv::Vec3d(rv[i]), cv::Vec3d(tv[i]));
                cv::Matx44d T0 = v0.cam == 0 ? Tc : cal.T21.inv() * Tc;
                if (T0(2, 3) <= 0) continue;
                double r2;
                cv::Matx44d Tr = refine(T0, views, cal, r2);
                cands.push_back({r2, Tr});
            }
            double best = 1e18;
            for (const auto& c : cands) best = std::min(best, c.first);
            double bestAng = 1e18;
            for (const auto& c : cands) {
                if (c.first >= 1.5 * best + 0.3) continue;
                double a = rotAngle(rotOf(*prev), rotOf(c.second));
                if (a < bestAng) bestAng = a, T = c.second, rms = c.first;
            }
        }
    }
    PoseResult pr;
    pr.T = T;
    pr.rms_px = rms;
    std::set<int> all;
    bool anyShared = false;
    for (const auto& [id, c] : o1) all.insert(id), anyShared = anyShared || o2.count(id);
    for (const auto& [id, c] : o2) all.insert(id);
    pr.n_tags = static_cast<int>(all.size());
    pr.mode = anyShared ? "stereo" : (o1.empty() ? "mono2" : "mono");
    return pr;
}

// ----------------------------------------------------------------------------------- Kalman
void PointKF::reset(const cv::Vec3d& z, double t, double s) {
    x_ = cv::Vec<double, 6>(z[0], z[1], z[2], 0, 0, 0);
    P_ = cv::Matx<double, 6, 6>::zeros();
    for (int i = 0; i < 3; ++i) P_(i, i) = s * s, P_(i + 3, i + 3) = 4.0;
    t_ = tMeas_ = t;
    misses_ = 0;
    init_ = true;
}

void PointKF::predict(double t) {
    if (!init_) return;
    double dt = std::max(0.0, t - t_);
    if (dt == 0) return;
    auto F = cv::Matx<double, 6, 6>::eye();
    cv::Matx<double, 6, 6> Q = cv::Matx<double, 6, 6>::zeros();
    for (int i = 0; i < 3; ++i) {
        F(i, i + 3) = dt;
        Q(i, i) = q_ * dt * dt * dt / 3;
        Q(i, i + 3) = Q(i + 3, i) = q_ * dt * dt / 2;
        Q(i + 3, i + 3) = q_ * dt;
    }
    x_ = F * x_;
    P_ = F * P_ * F.t() + Q;
    t_ = t;
}

void PointKF::update(const cv::Vec3d& z, double t, double s) {
    if (!init_ || t - tMeas_ > maxCoast_) return reset(z, t, s);
    predict(t);
    cv::Matx33d S = P_.get_minor<3, 3>(0, 0) + cv::Matx33d::eye() * (s * s);
    cv::Vec3d y = z - pos();
    double d2 = (y.t() * S.inv() * y)(0);
    if (d2 > gate_) {
        if (++misses_ > 3) reset(z, t, s);
        return;
    }
    cv::Matx<double, 6, 3> PHt = P_.get_minor<6, 3>(0, 0);
    cv::Matx<double, 6, 3> K = PHt * S.inv();
    x_ += K * y;
    cv::Matx<double, 6, 6> KH = cv::Matx<double, 6, 6>::zeros();
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 3; ++j) KH(i, j) = K(i, j);
    P_ = (cv::Matx<double, 6, 6>::eye() - KH) * P_;
    tMeas_ = t;
    misses_ = 0;
}

// ----------------------------------------------------------------------------------- source
Source Source::open(const std::string& spec, cv::Size size, int fps) {
    Source s;
    auto colon = spec.find(':');
    s.kind_ = spec.substr(0, colon);
    std::string arg = colon == std::string::npos ? "" : spec.substr(colon + 1);
    auto cam = [&](int dev) {
        auto c = std::make_shared<cv::VideoCapture>(dev, cv::CAP_V4L2);
        c->set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        if (size.width) c->set(cv::CAP_PROP_FRAME_WIDTH, size.width), c->set(cv::CAP_PROP_FRAME_HEIGHT, size.height);
        if (fps) c->set(cv::CAP_PROP_FPS, fps);
        c->set(cv::CAP_PROP_BUFFERSIZE, 1);
        if (!c->isOpened()) throw std::runtime_error("cannot open camera " + std::to_string(dev));
        return c;
    };
    if (s.kind_ == "sbs") {
        s.caps_ = {cam(std::stoi(arg))};
        s.sbs_ = true;
    } else if (s.kind_ == "dual") {
        auto comma = arg.find(',');
        s.caps_ = {cam(std::stoi(arg.substr(0, comma))), cam(std::stoi(arg.substr(comma + 1)))};
    } else if (s.kind_ == "mono") {
        s.caps_ = {cam(std::stoi(arg))};
    } else if (s.kind_ == "video") {
        auto comma = arg.find(',');
        s.sbs_ = comma != std::string::npos && arg.substr(comma + 1) == "sbs";
        auto c = std::make_shared<cv::VideoCapture>(arg.substr(0, comma));
        if (!c->isOpened()) throw std::runtime_error("cannot open video " + arg);
        s.fps_ = c->get(cv::CAP_PROP_FPS) > 0 ? c->get(cv::CAP_PROP_FPS) : 30;
        s.caps_ = {c};
        s.live_ = false;
    } else {
        throw std::runtime_error("unknown source " + spec + " (sbs:N | dual:A,B | mono:N | video:PATH[,sbs])");
    }
    return s;
}

bool Source::read(cv::Mat& left, cv::Mat& right, double& t) {
    cv::Mat f;
    if (caps_.size() == 2) {
        caps_[0]->grab();
        caps_[1]->grab();
        t = now();
        return caps_[0]->retrieve(left) && caps_[1]->retrieve(right);
    }
    if (!caps_[0]->read(f) || f.empty()) return false;
    t = live_ ? now() : (++n_) / fps_;
    if (sbs_) {
        int m = f.cols / 2;
        left = f(cv::Rect(0, 0, m, f.rows)).clone();
        right = f(cv::Rect(m, 0, f.cols - m, f.rows)).clone();
    } else {
        left = f;
        right.release();
    }
    return true;
}

// ----------------------------------------------------------------------------------- tracker
struct Tracker::Impl {
#if SHINAI_NEW_ARUCO
    cv::aruco::ArucoDetector det;
    explicit Impl(int dict) {
        cv::aruco::DetectorParameters p;
        p.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
        det = cv::aruco::ArucoDetector(cv::aruco::getPredefinedDictionary(dict), p);
    }
#else
    cv::Ptr<cv::aruco::Dictionary> dict;
    cv::Ptr<cv::aruco::DetectorParameters> params;
    explicit Impl(int d) {
        dict = cv::aruco::getPredefinedDictionary(d);
        params = cv::aruco::DetectorParameters::create();
        // OpenCV < 4.7 refines every corner with a FIXED 5 px window, which is too big for small/far tags
        // (measured 1.3-1.6 px corner error on 17 px tags). Detect unrefined and refine per tag below with a
        // window proportional to the tag's size, as OpenCV >= 4.7 does.
        params->cornerRefinementMethod = cv::aruco::CORNER_REFINE_NONE;
    }
#endif
};

Tracker::Tracker(Model model, Calibration cal, double q) : model_(std::move(model)), cal_(std::move(cal)) {
    impl_ = std::make_shared<Impl>(dictId(model_.dictionary));
    for (size_t i = 0; i < model_.swords.size(); ++i) tracks_.push_back({PointKF(q), PointKF(q), {}, {}, {0, 1, 0}, false, 0, {}});
}

void Tracker::setWorld(const std::string& spec, const std::string& savePath) {
    worldSave_ = savePath;
    if (spec == "camera" || spec.empty()) return;          // upright camera frame (the default Tw_)
    if (spec == "camera_raw") {
        Tw_ = cv::Matx44d::eye();
        worldName_ = "camera1";
        return;
    }
    if (spec == "auto") {
        std::ifstream probe(savePath);
        if (!savePath.empty() && probe.good()) return setWorld(savePath, savePath);
        worldLocked_ = false;
        return;
    }
    cv::FileStorage fs(spec, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!fs.isOpened()) throw std::runtime_error("cannot open world file " + spec);
    auto n = fs["T_world_cam1"];
    int i = 0;
    for (const auto& row : n) {
        int j = 0;
        for (const auto& v : row) Tw_(i, j++) = static_cast<double>(v);
        ++i;
    }
    if (!fs["rig"].empty()) fs["rig"] >> worldName_;
    else worldName_ = "world";
    std::cout << "[world] loaded " << spec << " (" << worldName_ << ")\n";
}

Detections Tracker::detect(const cv::Mat& img) const {
    Detections out;
    if (img.empty()) return out;
    cv::Mat g;
    if (img.channels() == 3) cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
    else g = img;
    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
#if SHINAI_NEW_ARUCO
    impl_->det.detectMarkers(g, corners, ids);
#else
    cv::aruco::detectMarkers(g, impl_->dict, corners, ids, impl_->params);
    for (auto& c : corners) {
        double side = 0;
        for (int k = 0; k < 4; ++k) side += cv::norm(c[k] - c[(k + 1) % 4]) / 4;
        // a module (bit cell) of DICT_ARUCO_ORIGINAL is side/7; stay inside ~half a cell
        int win = std::max(1, std::min(5, static_cast<int>(std::lround(side / 7.0 * 0.5))));
        cv::cornerSubPix(g, c, cv::Size(win, win), cv::Size(-1, -1),
                         cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 30, 0.01));
    }
#endif
    for (size_t i = 0; i < ids.size(); ++i) {
        if (out.count(ids[i])) continue;
        std::array<cv::Point2d, 4> c;
        for (int k = 0; k < 4; ++k) c[k] = corners[i][k];
        out[ids[i]] = c;
    }
    return out;
}

cv::Vec3d Tracker::toWorld(const cv::Vec3d& p) const { return apply(Tw_, p); }
cv::Vec3d Tracker::dirToWorld(const cv::Vec3d& d) const { return rotOf(Tw_) * d; }

std::vector<SwordPose> Tracker::process(const cv::Mat& left, const cv::Mat& right, double t) {
    // detect the two eyes in parallel
    std::future<Detections> f2;
    if (cal_.stereo && !right.empty()) f2 = std::async(std::launch::async, [&] { return detect(right); });
    lastD1_ = detect(left);
    lastD2_ = f2.valid() ? f2.get() : Detections{};
    lastPoses_.clear();
    if (!worldLocked_) {
        for (const auto& rig : model_.rigs) {
            auto pr = estimatePose(rig, lastD1_, lastD2_, cal_);
            if (!pr || pr->n_tags < 4) continue;
            lastPoses_[rig.name] = *pr;
            worldAcc_.push_back(pr->T.inv());
            if (worldAcc_.size() >= 15) {
                cv::Vec3d tm;
                cv::Matx33d Rs = cv::Matx33d::zeros();
                for (const auto& a : worldAcc_) tm += transOf(a), Rs += rotOf(a);
                tm /= double(worldAcc_.size());
                cv::SVD svd(cv::Mat(Rs), cv::SVD::FULL_UV);
                cv::Mat U = svd.u, Vt = svd.vt, Dg = cv::Mat::eye(3, 3, CV_64F);
                Dg.at<double>(2, 2) = cv::determinant(U * Vt) < 0 ? -1 : 1;
                Tw_ = makeT(cv::Matx33d(cv::Mat(U * Dg * Vt)), tm);
                worldLocked_ = true;
                worldName_ = rig.name;
                std::cout << "[world] locked to " << rig.name << ": camera 1 at " << vec(tm * 1000, 1) << " mm\n";
                if (!worldSave_.empty()) {
                    std::ofstream f(worldSave_);
                    f << "{\n \"rig\": \"" << rig.name << "\",\n \"T_world_cam1\": [";
                    for (int i = 0; i < 4; ++i) {
                        f << (i ? ", " : "") << "[";
                        for (int j = 0; j < 4; ++j) f << (j ? ", " : "") << std::setprecision(12) << Tw_(i, j);
                        f << "]";
                    }
                    f << "],\n \"saved_by\": \"shinai_track (C++)\"\n}\n";
                }
            }
            break;
        }
    }
    std::vector<SwordPose> out;
    for (size_t k = 0; k < model_.swords.size(); ++k) {
        const Sword& s = model_.swords[k];
        Track& tr = tracks_[k];
        auto pb = estimatePose(s.base, lastD1_, lastD2_, cal_, tr.prevBase);
        auto pt = estimatePose(s.tip, lastD1_, lastD2_, cal_, tr.prevTip);
        const cv::Vec3d L(0, 0, s.length);
        auto sigma = [](const PoseResult& p) { return p.mode == "stereo" ? kStereoSigma : kMonoSigma; };
        std::optional<cv::Vec3d> spine;
        if (pb) {
            tr.prevBase = pb->T;
            lastPoses_[s.base.name] = *pb;
            tr.kf1.update(toWorld(transOf(pb->T)), t, sigma(*pb));
            spine = dirToWorld(cv::Vec3d(pb->T(0, 1), pb->T(1, 1), pb->T(2, 1)));
            if (!pt) tr.kf2.update(toWorld(apply(pb->T, L)), t, kExtrapSigma);
        }
        if (pt) {
            tr.prevTip = pt->T;
            lastPoses_[s.tip.name] = *pt;
            tr.kf2.update(toWorld(transOf(pt->T)), t, sigma(*pt));
            if (!pb) {
                tr.kf1.update(toWorld(apply(pt->T, -L)), t, kExtrapSigma);
                spine = dirToWorld(cv::Vec3d(pt->T(0, 1), pt->T(1, 1), pt->T(2, 1)));
            }
        }
        if (spine) {   // exponential smoothing, tau = 30 ms
            if (!tr.hasSpine || t - tr.spineT > 0.5) tr.spine = *spine;
            else {
                double a = 1 - std::exp(-std::max(t - tr.spineT, 0.0) / 0.03);
                tr.spine = (1 - a) * tr.spine + a * *spine;
            }
            tr.spine /= cv::norm(tr.spine);
            tr.hasSpine = true;
            tr.spineT = t;
        }
        tr.kf1.predict(t);
        tr.kf2.predict(t);
        SwordPose m;
        m.t = t;
        m.frame = frame_;
        m.sword = s.name;
        m.side = s.side;
        m.frame_id = worldName_;
        bool stale = tr.kf1.stale(t) && tr.kf2.stale(t);
        m.valid = tr.kf1.ok() && tr.kf2.ok() && !stale;
        m.source = !(tr.kf1.ok() && tr.kf2.ok()) ? "lost" : (pb ? pb->mode : pt ? pt->mode : (stale ? "lost" : "predicted"));
        m.base_seen = pb.has_value();
        m.tip_seen = pt.has_value();
        m.n_tags = (pb ? pb->n_tags : 0) + (pt ? pt->n_tags : 0);
        m.rms_px = std::max(pb ? pb->rms_px : 0.0, pt ? pt->rms_px : 0.0);
        m.spine = tr.spine;
        if (tr.kf1.ok()) m.p1 = tr.kf1.pos(), m.v1 = tr.kf1.vel();
        if (tr.kf2.ok()) m.p2 = tr.kf2.pos(), m.v2 = tr.kf2.vel();
        tr.last = m;
        out.push_back(m);
    }
    ++frame_;
    if (tPrev_ > 0 && t > tPrev_) fps_ = fps_ > 0 ? 0.9 * fps_ + 0.1 / (t - tPrev_) : 1 / (t - tPrev_);
    tPrev_ = t;
    return out;
}

cv::Mat Tracker::draw(const cv::Mat& left, const cv::Mat& right) const {
    std::vector<cv::Mat> outs;
    for (int cam = 0; cam < 2; ++cam) {
        const cv::Mat& img = cam == 0 ? left : right;
        if (img.empty() || (cam == 1 && !cal_.stereo)) continue;
        cv::Mat v = img.clone();
        const auto& dets = cam == 0 ? lastD1_ : lastD2_;
        for (const auto& [id, c] : dets) {
            for (int k = 0; k < 4; ++k) cv::line(v, c[k], c[(k + 1) % 4], {0, 255, 0}, 2);
            cv::putText(v, std::to_string(id), c[0], cv::FONT_HERSHEY_SIMPLEX, 0.8, {255, 0, 0}, 2);
        }
        for (const auto& [name, pr] : lastPoses_) {
            cv::Matx44d T = cam == 0 ? pr.T : cal_.T21 * pr.T;
            cv::Vec3d rv, tv;
            toRt(T, rv, tv);
            cv::drawFrameAxes(v, cal_.K[cam], cal_.D[cam], rv, tv, 0.04f, 3);
        }
        cv::Matx44d Wi = Tw_.inv();
        for (const auto& tr : tracks_) {
            if (!tr.last.valid) continue;
            std::vector<cv::Point3d> pc = {apply(Wi, tr.last.p1), apply(Wi, tr.last.p2)};
            if (cam == 1) pc = {apply(cal_.T21, pc[0]), apply(cal_.T21, pc[1])};
            if (pc[0].z < 0.05 || pc[1].z < 0.05) continue;
            std::vector<cv::Point2d> px;
            cv::projectPoints(pc, cv::Vec3d(), cv::Vec3d(), cal_.K[cam], cal_.D[cam], px);
            cv::Scalar col = tr.last.side == "left" ? cv::Scalar(0, 200, 255) : cv::Scalar(255, 120, 0);
            cv::line(v, px[0], px[1], col, 4);
            cv::circle(v, px[0], 10, col, -1);
            cv::circle(v, px[1], 10, {0, 0, 255}, -1);
        }
        outs.push_back(v);
    }
    cv::Mat vis;
    if (outs.size() == 2) cv::hconcat(outs, vis);
    else vis = outs.empty() ? cv::Mat() : outs[0];
    if (!vis.empty()) {
        std::ostringstream s;
        s << std::fixed << std::setprecision(1) << fps_ << " fps  world: " << worldName_ << (worldLocked_ ? "" : " (searching rig)");
        cv::putText(vis, s.str(), {15, 40}, cv::FONT_HERSHEY_SIMPLEX, 1.2, {0, 255, 255}, 3);
    }
    return vis;
}

void Tracker::run(Source& src, const PoseCallback& cb, bool show) {
    cv::Mat l, r;
    double t;
    stop_ = false;
    while (!stop_) {
        if (!src.read(l, r, t)) {
            if (src.live()) continue;
            break;
        }
        auto poses = process(l, r, t);
        if (cb) cb(poses);
        if (show) {
            cv::Mat vis = draw(l, r), small;
            double s = 1600.0 / vis.cols;
            cv::resize(vis, small, {}, s, s);
            cv::imshow("shinai tracker (C++)", small);
            int k = cv::waitKey(1) & 0xFF;
            if (k == 'q' || k == 27) break;
        }
    }
}

}  // namespace shinai
