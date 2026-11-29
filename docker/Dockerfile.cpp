# C++ tracker (shinai_track). Ubuntu 24.04 ships OpenCV 4.6 + the contrib aruco module.
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake make libopencv-dev libopencv-contrib-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY cpp ./cpp
RUN cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j"$(nproc)"

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libopencv-core406t64 libopencv-imgproc406t64 \
      libopencv-calib3d406t64 libopencv-videoio406t64 libopencv-highgui406t64 libopencv-objdetect406t64 \
      libopencv-contrib406t64 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /src/cpp/build/shinai_track /usr/local/bin/shinai_track
COPY cpp/config ./cpp/config
COPY calibration ./calibration
ENTRYPOINT ["shinai_track", "--model", "/app/cpp/config/model.yaml", "--calib", "/app/calibration/stereo.yaml", "--world-file", "/app/calibration/world.json"]
CMD ["--source", "sbs:2", "--size", "3200x1200", "--udp", "127.0.0.1:5005", "--print"]
