# Vendored: ASG4_OOP (perception, control, real-car capture)

Source: https://github.com/aviya1221/ASG4_OOP, commit `65c800d20884aa7bd5c55afdf63bf7722127ba45`
(2026-12-08 23:53), copied unchanged on 2026-12-09.

Copied: `app/pipeline.py`, `app/control/{latency_comp,pd_image,pure_pursuit,selector}.py` + `config/*.yaml`,
`app/vision/{bev,camera_model,edge_track,lane_detector,lane_filter,lane_state}.py` + `config/`,
`app/real/{capture,config,protocol,real_car,fake_car}.py` + `config/real_car.yaml`,
`app/sim/vehicle.py` + `config/car*.yaml` (car profiles for the delay model only; `app/sim/__init__.py` is new and empty).

Used by `src/mobilcar/asg_engine.py` (engine "asg", demos 9-11) and `src/mobilcar/udp_video.py`
(the car's UDP video). Do not edit these files: to update, copy a newer commit and re-run the tests
(`tests/test_asg_engine.py`, `tests/test_udp_video.py`) and `tools/sim_lap.py`.
Our changes on top of it live in our own files (outside line, straight speed, the keep-centre gains in the
demo configs).
