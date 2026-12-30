# Data

The synthetic experiments generate their data in memory from `configs/*.yaml`;
nothing needs to be downloaded for them.

- `raw/`: original recordings. Read-only and gitignored.
- `processed/`: normalized streams derived from `raw/`. Gitignored.

Small deterministic fixtures for tests are generated inside the tests
(see `tests/python/test_euroc.py`) or live in `tests/fixtures/`.

## EuRoC MAV (real IMU recordings)

Source: ETH Zurich, *The EuRoC micro aerial vehicle datasets* (Burri et al.,
IJRR 2016), <https://projects.asl.ethz.ch/datasets/euroc-mav/>. The files are
hosted in the ETH Research Collection (DOI 10.3929/ethz-b-000690084) as one
archive per environment (`machine_hall.zip` is 12.7 GB and holds all five
Machine Hall sequences, each as an ASL-format `.zip` plus a ROS `.bag`).

AeroTrace reads each sequence `.zip` in ASL format directly, without
extracting it. Place them at:

```
data/raw/euroc/MH_01_easy.zip      # 1.57 GB, CRC-32 0xa1c54dd7  (machine_hall.zip)
data/raw/euroc/V1_01_easy.zip      # 1.15 GB, CRC-32 0x1abe6a0d  (vicon_room1.zip, 6.0 GB)
```

and make them read-only (`chmod a-w`). `mav0/imu0/`,
`mav0/state_groundtruth_estimate0/` and `mav0/cam0/`, `mav0/cam1/` (stereo
images, read straight from the zip) are used.

To get one sequence without downloading the whole 12.7 GB archive: the
server supports HTTP range requests, so the inner `MH_01_easy.zip` can be
streamed out of its environment archive (read the outer archive's central
directory, then fetch only that member's byte range and inflate it). Verify
the CRC-32 above afterwards.

Tests that need the real file are skipped when it is absent.
