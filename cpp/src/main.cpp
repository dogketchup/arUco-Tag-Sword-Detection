// shinai_track - C++ sword pose streamer.
//
//   ./shinai_track [--source sbs:2] [--size 3200x1200] [--calib ../calibration/stereo.yaml]
//                  [--model config/model.yaml] [--world auto|camera|path.json] [--udp 127.0.0.1:5005]
//                  [--show] [--print] [--frames N]
//
// Edit onPoses() below to change where the poses go. By default they are sent as JSON over UDP, in
// exactly the format the Python tracker uses, so viz/mujoco_viewer.py works unchanged.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <csignal>
#include <cstdio>
#include <iostream>
#include <string>

#include "shinai/tracker.hpp"

namespace {

struct Udp {
    int fd = -1;
    sockaddr_in addr{};
    bool open(const std::string& hostport) {
        auto c = hostport.rfind(':');
        if (c == std::string::npos) return false;
        fd = socket(AF_INET, SOCK_DGRAM, 0);
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(std::stoi(hostport.substr(c + 1))));
        inet_pton(AF_INET, hostport.substr(0, c).c_str(), &addr.sin_addr);
        return fd >= 0;
    }
    void send(const std::string& s) const {
        if (fd >= 0) sendto(fd, s.data(), s.size(), 0, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
    }
};

Udp g_udp;
bool g_print = false;
shinai::Tracker* g_tracker = nullptr;

// ============================================================================================
// THE CALLBACK: called once per camera frame with one SwordPose per sword.
// Each pose = head (t, frame, sword, side, valid, source, tip_seen, n_tags, spine, frame_id)
//           + p1, p2 (metres) + v1, v2 (m/s), in the world frame.
// Replace / extend the body to send poses wherever you need (robot controller, file, ROS, ...).
// ============================================================================================
void onPoses(const std::vector<shinai::SwordPose>& poses) {
    for (const auto& p : poses) g_udp.send(p.toJson());

    if (g_print) {
        static double last = 0;
        if (!poses.empty() && poses[0].t - last > 0.5) {
            last = poses[0].t;
            for (const auto& p : poses)
                std::printf("%-8s %-9s tags=%2d valid=%d p1=(%.3f %.3f %.3f) p2=(%.3f %.3f %.3f) |v2|=%.2f m/s (%.1f fps)\n",
                            p.sword.c_str(), p.source.c_str(), p.n_tags, int(p.valid), p.p1[0], p.p1[1], p.p1[2], p.p2[0],
                            p.p2[1], p.p2[2], std::sqrt(p.v2.dot(p.v2)), g_tracker ? g_tracker->fps() : 0.0);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string source = "sbs:2", size = "3200x1200", calib = SHINAI_ROOT "/calibration/stereo.yaml",
                model = SHINAI_ROOT "/cpp/config/model.yaml", world = "auto", worldFile = SHINAI_ROOT "/calibration/world.json",
                udp = "127.0.0.1:5005";
    bool show = false;
    long maxFrames = -1;
    double q = 200;
    int fps = 60;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--source") source = next();
        else if (a == "--size") size = next();
        else if (a == "--calib") calib = next();
        else if (a == "--model") model = next();
        else if (a == "--world") world = next();
        else if (a == "--world-file") worldFile = next();
        else if (a == "--udp") udp = next();
        else if (a == "--q") q = std::stod(next());
        else if (a == "--fps") fps = std::stoi(next());
        else if (a == "--show") show = true;
        else if (a == "--print") g_print = true;
        else if (a == "--frames") maxFrames = std::stol(next());
        else {
            std::cerr << "usage: shinai_track [--source sbs:2|dual:A,B|mono:N|video:PATH[,sbs]] [--size WxH] [--calib stereo.yaml]\n"
                         "                    [--model model.yaml] [--world auto|camera|camera_raw|world.json] [--udp host:port|''] [--q 200] [--fps 60]\n"
                         "                    [--show] [--print] [--frames N]\n";
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }
    try {
        auto cal = shinai::Calibration::load(calib);
        shinai::Tracker tracker(shinai::Model::load(model), cal, q);
        g_tracker = &tracker;
        tracker.setWorld(world, worldFile);
        cv::Size sz;
        if (auto x = size.find('x'); x != std::string::npos) sz = {std::stoi(size.substr(0, x)), std::stoi(size.substr(x + 1))};
        auto src = shinai::Source::open(source, sz, fps);
        if (!udp.empty() && g_udp.open(udp)) std::cout << "UDP stream -> " << udp << "\n";
        std::cout << "calibration: " << (cal.stereo ? "stereo" : "mono") << "  world: " << tracker.worldName() << "\n";
        long n = 0;
        tracker.run(src, [&](const std::vector<shinai::SwordPose>& poses) {
            onPoses(poses);
            if (maxFrames > 0 && ++n >= maxFrames) tracker.stop();
        }, show);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
