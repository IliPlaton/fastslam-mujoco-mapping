# Rao-Blackwellized FastSLAM for Simultaneous Localization and Mapping

## Project Overview
This repository contains a full implementation of the FastSLAM algorithm deployed on an autonomous differential robot navigating within the MuJoCo physics engine simulator. The environment consists of an enclosed workspace featuring an interior wall configuration spelling the letters "UOC". 

The architecture is built on Rao-Blackwellized factorization, which mathematically separates robot pose uncertainty from map uncertainty. Under this assumption, mapping becomes a deterministic problem once the trajectory is established. The framework instantiates a particle filter where each independent particle maintains its own robot pose hypothesis and builds its own occupancy grid map.

---

## Algorithmic Architecture and Core Tasks

### 1. Kinematic Motion Model
* **Odometry Propagation:** Particles are advanced through a standard three-parameter probabilistic robotics motion model decomposed into a primary rotation, a translation, and a secondary stabilization rotation.
* **Gaussian Perturbation:** Independent Gaussian noise is applied to each motion component to reflect real-world mechanical slip and sensor noise boundaries.

### 2. Occupancy Grid Map Update
* **Inverse Sensor Model:** Individual particle maps update their internal log-odds occupancy matrices based on real-time laser rangefinders.
* **Bresenham Ray Tracing:** The algorithm computes global coordinates for laser endpoints and traces all intervening grids between the robot position and target beams. Traversed cells are adjusted via log-odds free probabilities, while target intersections register occupied log-odds. The full matrix is safely clipped to a stable numerical array bounded by log-odds limits.

### 3. Measurement Modeling and Scan Refinement
The architecture supports four distinct localization and mapping configurations:
* **Baseline Configuration:** Evaluates particle accuracy using odometry sampling paired with a standard Gaussian range-error laser sensor model.
* **Scan-Matching Proposal Refinement (FastSLAM 2.0 Inspired):** Executes a discrete grid search around estimated odometry positions to align laser beams directly with the existing particle map, yielding refined pose estimates before scoring.
* **Endpoint Likelihood Sensor Model:** Bypasses raycasting by checking if raw laser endpoints fall directly onto pre-mapped occupied cells, penalizing particles that place structural features into free or unknown grid blocks.
* **Combined Strategic Approach:** Blends active scan-matching proposals with likelihood fields to achieve crisp, structurally consistent maps and tight particle concentration.

### 4. Low-Variance Resampling
* **Systematic Resampling:** Eliminates inaccurate path hypotheses and duplicates high-weight particles based on observation alignment scores. 
* **Memory Isolation:** To prevent cross-contamination across particles, the resampling step enforces deep copies of log-odds matrices, resetting all surviving particle weights uniformly to 1/N.

---

## File Structure
* `slam.py`: Active ROS2 SLAM node defining particle data classes, inverse sensor loops, Bresenham raycasting configurations, scan match lookups, and resampling operations.
* `CS_475__Assignment_5.pdf`: Complete technical report mapping evaluation workflows, parameter indices, failure code debugging, and comparative performance analyses.