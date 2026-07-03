#!/usr/bin/env python3

# Iliana Platona csdp1436

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


@dataclass
class Particle:
    """
    Represents a single hypothesis of the robot's pose and its corresponding map.
    
    Attributes:
        x: Robot's x position in the map (meters).
        y: Robot's y position in the map (meters).
        theta: Robot's heading / yaw angle (radians).
        weight: Importance weight of this particle (0 to 1, all positive weights sum to 1).
        log_odds_map: 2D Numpy array storing the map representation. 
                      Values > 0 mean occupied, < 0 mean free, 0 means unknown.
    """
    x: float
    y: float
    theta: float
    weight: float
    log_odds_map: np.ndarray


class FastSlamNode(Node):
    """
    Student template for Assignment 5 (FastSLAM).

    Required TODO functions:
    1) motion_update(...)
    2) update_particle_map(...)
    3) expected_scan_from_map(...)
    4) compute_particle_weight(...)
    5) low_variance_resample(...)
    6) scan_match_refine_pose(...)   [improvement method A]
    7) compute_endpoint_likelihood_weight(...) [improvement method B]
    """

    def __init__(self) -> None:
        super().__init__("fastslam")

        # Map parameters.
        self.declare_parameter("map_resolution", 0.05)
        self.declare_parameter("map_size_m", 10.0)
        self.declare_parameter("map_origin_x", -5.0)
        self.declare_parameter("map_origin_y", -5.0)
        self.declare_parameter("map_frame", "odom")
        self.declare_parameter("unknown_value", 50)
        self.declare_parameter("occ_threshold", 65)

        # FastSLAM parameters.
        self.declare_parameter("num_particles", 20)
        self.declare_parameter("scan_stride", 6)
        self.declare_parameter("process_every_n_scans", 2)
        self.declare_parameter("resample_every_n_updates", 1)
        self.declare_parameter("random_seed", -1)

        # Method switches for improved pose accuracy.
        # proposal_mode: odometry | scan_match
        # sensor_model: l2 | endpoint_likelihood | gaussian
        self.declare_parameter("proposal_mode", "odometry")
        self.declare_parameter("sensor_model", "gaussian")

        # Initial pose for particles.
        self.declare_parameter("initial_x", -4.0)
        self.declare_parameter("initial_y", -3.6)
        self.declare_parameter("initial_yaw", 0.0)
        self.declare_parameter("initial_spread_xy", 0.15)
        self.declare_parameter("initial_spread_yaw", 0.12)

        # Motion model noise.
        self.declare_parameter("motion_noise_trans", 0.03)
        self.declare_parameter("motion_noise_rot", 0.05)

        # Occupancy update parameters.
        self.declare_parameter("l_free", -0.40)
        self.declare_parameter("l_occ", 0.85)
        self.declare_parameter("min_log_odds", -5.0)
        self.declare_parameter("max_log_odds", 5.0)

        # Expected-scan (weight) parameters.
        self.declare_parameter("ray_step_m", 0.05)
        self.declare_parameter("weight_epsilon", 1e-6)

        # Scan-matching proposal parameters.
        self.declare_parameter("scan_match_xy_window", 0.12)
        self.declare_parameter("scan_match_theta_window", 0.14)
        self.declare_parameter("scan_match_xy_step", 0.06)
        self.declare_parameter("scan_match_theta_step", 0.07)
        self.declare_parameter("scan_match_beam_subsample", 2)
        self.declare_parameter("scan_match_prior_weight", 0.25)

        # Endpoint-likelihood sensor model parameters.
        self.declare_parameter("z_hit", 0.90)
        self.declare_parameter("z_rand", 0.10)
        
        # Gaussian configuration for weights
        self.declare_parameter("gaussian_sigma", 0.2)

        self.resolution = float(self.get_parameter("map_resolution").value)
        self.map_size_m = float(self.get_parameter("map_size_m").value)
        self.origin_x = float(self.get_parameter("map_origin_x").value)
        self.origin_y = float(self.get_parameter("map_origin_y").value)
        self.map_frame = str(self.get_parameter("map_frame").value)
        self.unknown_value = int(self.get_parameter("unknown_value").value)
        self.occ_threshold = int(self.get_parameter("occ_threshold").value)

        self.num_particles = int(self.get_parameter("num_particles").value)
        self.scan_stride = max(1, int(self.get_parameter("scan_stride").value))
        self.process_every_n_scans = max(
            1, int(self.get_parameter("process_every_n_scans").value)
        )
        self.resample_every_n_updates = max(
            1, int(self.get_parameter("resample_every_n_updates").value)
        )
        random_seed = int(self.get_parameter("random_seed").value)
        self.proposal_mode = str(self.get_parameter("proposal_mode").value).strip().lower()
        self.sensor_model = str(self.get_parameter("sensor_model").value).strip().lower()

        self.initial_x = float(self.get_parameter("initial_x").value)
        self.initial_y = float(self.get_parameter("initial_y").value)
        self.initial_yaw = float(self.get_parameter("initial_yaw").value)
        self.initial_spread_xy = float(self.get_parameter("initial_spread_xy").value)
        self.initial_spread_yaw = float(self.get_parameter("initial_spread_yaw").value)

        self.motion_noise_trans = float(self.get_parameter("motion_noise_trans").value)
        self.motion_noise_rot = float(self.get_parameter("motion_noise_rot").value)

        self.l_free = float(self.get_parameter("l_free").value)
        self.l_occ = float(self.get_parameter("l_occ").value)
        self.min_log_odds = float(self.get_parameter("min_log_odds").value)
        self.max_log_odds = float(self.get_parameter("max_log_odds").value)

        self.ray_step_m = float(self.get_parameter("ray_step_m").value)
        self.weight_epsilon = float(self.get_parameter("weight_epsilon").value)

        self.scan_match_xy_window = float(self.get_parameter("scan_match_xy_window").value)
        self.scan_match_theta_window = float(
            self.get_parameter("scan_match_theta_window").value
        )
        self.scan_match_xy_step = float(self.get_parameter("scan_match_xy_step").value)
        self.scan_match_theta_step = float(
            self.get_parameter("scan_match_theta_step").value
        )
        self.scan_match_beam_subsample = max(
            1, int(self.get_parameter("scan_match_beam_subsample").value)
        )
        self.scan_match_prior_weight = float(
            self.get_parameter("scan_match_prior_weight").value
        )

        self.z_hit = float(self.get_parameter("z_hit").value)
        self.z_rand = float(self.get_parameter("z_rand").value)
        
        self.gaussian_sigma = float(self.get_parameter("gaussian_sigma").value)

        if self.proposal_mode not in {"odometry", "scan_match"}:
            self.get_logger().warning(
                f"Unknown proposal_mode '{self.proposal_mode}', fallback to 'odometry'."
            )
            self.proposal_mode = "odometry"
        if self.sensor_model not in {"l2", "endpoint_likelihood", "gaussian"}:
            self.get_logger().warning(
                f"Unknown sensor_model '{self.sensor_model}', fallback to 'gaussian'."
            )
            self.sensor_model = "gaussian"

        self.height = int(round(self.map_size_m / self.resolution))
        self.width = int(round(self.map_size_m / self.resolution))

        if random_seed >= 0:
            self.rng = np.random.default_rng(random_seed)
        else:
            self.rng = np.random.default_rng()

        self.particles: List[Particle] = self.initialize_particles()
        self.latest_pose: Optional[Tuple[float, float, float]] = None
        self.prev_pose: Optional[Tuple[float, float, float]] = None

        self.scan_counter = 0
        self.update_counter = 0

        self.create_subscription(Odometry, "/odom", self.odom_callback, 20)
        self.create_subscription(LaserScan, "/scan", self.scan_callback, 10)

        self.map_pub = self.create_publisher(OccupancyGrid, "/map", 10)
        self.particles_pub = self.create_publisher(PoseArray, "/particles", 10)
        self.best_pose_pub = self.create_publisher(PoseStamped, "/best_particle_pose", 10)

        self.get_logger().info(
            "FastSLAM student template started. "
            f"proposal_mode={self.proposal_mode}, sensor_model={self.sensor_model}. "
            "Implement TODO functions in slam_for_stu.py."
        )

    def initialize_particles(self) -> List[Particle]:
        particles: List[Particle] = []
        w0 = 1.0 / float(self.num_particles)
        for _ in range(self.num_particles):
            px = self.initial_x + self.rng.normal(0.0, self.initial_spread_xy)
            py = self.initial_y + self.rng.normal(0.0, self.initial_spread_xy)
            ptheta = self.wrap_angle(
                self.initial_yaw + self.rng.normal(0.0, self.initial_spread_yaw)
            )
            pmap = np.zeros((self.height, self.width), dtype=np.float32)
            particles.append(Particle(px, py, ptheta, w0, pmap))
        return particles

    def odom_callback(self, msg: Odometry) -> None:
        self.latest_pose = self.extract_pose(msg)

    def scan_callback(self, scan_msg: LaserScan) -> None:
        if self.latest_pose is None:
            return

        self.scan_counter += 1
        if self.scan_counter % self.process_every_n_scans != 0:
            return

        if self.prev_pose is None:
            self.prev_pose = self.latest_pose
            return

        x_prev, y_prev, th_prev = self.prev_pose
        x_now, y_now, th_now = self.latest_pose
        
        # Calculate odometry difference
        dx = x_now - x_prev
        dy = y_now - y_prev
        dtheta = self.wrap_angle(th_now - th_prev)

        # Standard probabilistics robotics 3-parameter motion model
        # Decomposes path into: Rotation 1 -> Translation -> Rotation 2
        trans_dist = math.hypot(dx, dy)
        forward_proj = dx * math.cos(th_prev) + dy * math.sin(th_prev)
        direction = 1.0 if forward_proj >= 0.0 else -1.0
        
        if trans_dist < 0.001:
            rot1 = 0.0
            rot2 = dtheta
        else:
            rot1 = self.wrap_angle(math.atan2(dy * direction, dx * direction) - th_prev)
            rot2 = self.wrap_angle(dtheta - rot1)
            
        trans_dist *= direction

        beam_indices = list(range(0, len(scan_msg.ranges), self.scan_stride))
        if not beam_indices:
            return

        for i, particle in enumerate(self.particles):
            self.motion_update(particle, rot1, trans_dist, rot2)
            
            if self.proposal_mode == "scan_match":
                self.scan_match_refine_pose(particle, scan_msg, beam_indices)
                
            self.update_particle_map(particle, scan_msg, beam_indices)
            particle.weight = self.compute_particle_weight(particle, scan_msg, beam_indices)
            self.particles[i] = particle

        self.normalize_weights()
        best_particle = self.best_particle()
        self.publish_outputs(best_particle, scan_msg.header.stamp)

        self.update_counter += 1
        if self.update_counter % self.resample_every_n_updates == 0:
            self.particles = self.low_variance_resample(self.particles)

        self.prev_pose = self.latest_pose

    ######################################################################
    # TODO(student): implement FastSLAM core methods below.
    ######################################################################
    def motion_update(self, particle: Particle, rot1: float, trans: float, rot2: float) -> None:
        """
        TODO(student): Apply Probabilistic Robotics motion model to one particle.

        Suggested steps:
        1) Add rotational noise to rot1 using np.random.normal (std dev = motion_noise_rot).
        2) Add translational noise to trans using np.random.normal (std dev = motion_noise_trans).
        3) Add rotational noise to rot2 using np.random.normal (std dev = motion_noise_rot).
        4) Update particle.x and particle.y using the noisy trans and (particle.theta + noisy_rot1).
        5) Update particle.theta using noisy computations and wrap it to [-pi, pi] using `self.wrap_angle`.
        
        Formula:
            hat_rot1 = rot1 + noise
            hat_trans = trans + noise
            hat_rot2 = rot2 + noise
            x_new = x + hat_trans * cos(theta + hat_rot1)
            y_new = y + hat_trans * sin(theta + hat_rot1)
            theta_new = theta + hat_rot1 + hat_rot2
        """
        hat_rot1 = rot1 + np.random.normal(0.0, self.motion_noise_rot)  # 1
        hat_trans = trans + np.random.normal(0.0, self.motion_noise_trans)  # 2
        hat_rot2 = rot2 + np.random.normal(0.0, self.motion_noise_rot)  # 3
        particle.x += hat_trans * math.cos(particle.theta + hat_rot1)   # 4
        particle.y += hat_trans * math.sin(particle.theta + hat_rot1)   # 5
        particle.theta = self.wrap_angle(particle.theta + hat_rot1 + hat_rot2)  # 6

        # raise NotImplementedError("TODO: implement motion_update(...)")

    def scan_match_refine_pose(self, particle: Particle, scan_msg: LaserScan, beam_indices: Sequence[int]) -> None:
        """
        TODO(student): Improvement Method A (FastSLAM 2.0-inspired proposal)

        Purpose: Refine the odometry-predicted particle pose by local scan matching.

        Suggested steps:
        1) Subsample beam indices using `scan_match_beam_subsample` to speed up calculation.
        2) Extract only valid ranges (within range_min and range_max).
        3) Grid search candidate pose offsets around (x,y,theta):
             a) dx from -scan_match_xy_window to +scan_match_xy_window (step: scan_match_xy_step)
             b) dy from -scan_match_xy_window to +scan_match_xy_window (step: scan_match_xy_step)
             c) dtheta from -scan_match_theta_window to +scan_match_theta_window (step: scan_match_theta_step)
        4) For each (x+dx, y+dy, theta+dtheta), compute its alignment score. 
           Hint: Write and use a `scan_match_score` helper that iterates valid beams, 
                 projects them onto the grid using `world_to_grid()`, and sums their occupancy probability.
        5) Subtract a prior penalty to ensure it doesn't drift too far from odometry:
           prior_penalty = scan_match_prior_weight * ((dx/xy_norm)^2 + (dy/xy_norm)^2 + (dtheta/th_norm)^2)
        6) Update the particle's x,y,theta to the candidate pose with the highest score.
        """
        # 1
        subsampled = []
        for i in range(0, len(beam_indices), self.scan_match_beam_subsample):   
            subsampled.append(beam_indices[i]) 
        # 2
        valid_beams = []
        for i in subsampled:
            r = scan_msg.ranges[i]
            if scan_msg.range_min <= r <= scan_msg.range_max:  
                angle = scan_msg.angle_min + i * scan_msg.angle_increment
                valid_beams.append((r, angle))

        if not valid_beams:
            return        
        # 3
        dx_vals = np.arange(-self.scan_match_xy_window,
                     self.scan_match_xy_window + 1e-9,
                     self.scan_match_xy_step)
        dy_vals = np.arange(-self.scan_match_xy_window,
                            self.scan_match_xy_window + 1e-9,
                            self.scan_match_xy_step)
        dtheta_vals = np.arange(-self.scan_match_theta_window,
                         self.scan_match_theta_window + 1e-9,
                         self.scan_match_theta_step)
        # 4
        best_score = -math.inf
        best_dx, best_dy, best_dtheta = 0.0, 0.0, 0.0

        for dx in dx_vals:
            for dy in dy_vals:
                for dtheta in dtheta_vals:
                    cx = particle.x + dx
                    cy = particle.y + dy
                    ctheta = particle.theta + dtheta

                    raw_score = 0.0
                    for r, angle in valid_beams:
                        wx = cx + r * math.cos(ctheta + angle)
                        wy = cy + r * math.sin(ctheta + angle)
                        gx, gy = self.world_to_grid(wx, wy)
                        if 0 <= gx < self.width and 0 <= gy < self.height:
                            log_odds = particle.log_odds_map[gy, gx]
                            raw_score += 1.0 / (1.0 + math.exp(-log_odds))
                    # 5
                    prior_penalty = self.scan_match_prior_weight * ((dx / self.scan_match_xy_window)**2 +(dy / self.scan_match_xy_window)**2 +(dtheta / self.scan_match_theta_window) **2)                 
                    total_score = raw_score - prior_penalty

                    if total_score > best_score:
                                best_score = total_score
                                best_dx = dx
                                best_dy = dy
                                best_dtheta = dtheta

        # 6
        particle.x += best_dx
        particle.y += best_dy
        particle.theta = self.wrap_angle(particle.theta + best_dtheta)

        # raise NotImplementedError("TODO: implement scan_match_refine_pose(...)")

    def update_particle_map(self, particle: Particle, scan_msg: LaserScan, beam_indices: Sequence[int]) -> None:
        """
        TODO(student): Update one particle's occupancy grid using the inverse sensor model.

        Suggested steps:
        1) Determine the grid cell of the robot's current pose using `self.world_to_grid(particle.x, particle.y)`.
        2) For each laser beam index:
           a) Ignore if raw_range < range_min (NaN/close).
           b) Use actual range if valid, or range_max if the beam maxed out.
           c) Calculate the beam's global angle: particle.theta + scan_msg.angle_min + beam_idx * scan_msg.angle_increment.
           d) Calculate the endpoint (x_end, y_end) and cast it to grid coords (`self.world_to_grid`).
           e) Ray-trace from the robot cell to the endpoint cell using `self.bresenham()`.
        3) Assign log-odds:
           a) Every traversed cell (excluding the last hit) receives `self.l_free`. 
              (Use `self.is_inside_map` to prevent out-of-bounds mapping).
           b) If the beam hit a valid target, the last cell receives `self.l_occ`.
        4) Clip ALL values in particle.log_odds_map to lie between [min_log_odds, max_log_odds].
           (Hint: np.clip() is very fast)
        """
        # 1
        rx, ry = self.world_to_grid(particle.x, particle.y)

        # 2
        for beam_idx in beam_indices:
            raw_range = scan_msg.ranges[beam_idx]

            # a
            if math.isnan(raw_range) or raw_range < scan_msg.range_min:
                continue

            # b
            hit = raw_range <= scan_msg.range_max
            if hit:
                r = raw_range 
            else:
                r = scan_msg.range_max

            # c
            angle = particle.theta + scan_msg.angle_min + beam_idx * scan_msg.angle_increment

            # d
            x_end = particle.x + r * math.cos(angle)
            y_end = particle.y + r * math.sin(angle)
            gx, gy = self.world_to_grid(x_end, y_end)

            # e
            cells = self.bresenham((rx, ry), (gx, gy))

            # 3
            # a
            for cell in cells[:-1]:
                if self.is_inside_map(cell[0], cell[1]):
                    particle.log_odds_map[cell[1], cell[0]] += self.l_free

            # b
            if hit and self.is_inside_map(gx, gy):
                particle.log_odds_map[gy, gx] += self.l_occ

        # 4
        particle.log_odds_map = np.clip(particle.log_odds_map, self.min_log_odds, self.max_log_odds)

        # raise NotImplementedError("TODO: implement update_particle_map(...)")

    def expected_scan_from_map(self, particle: Particle, scan_msg: LaserScan, beam_indices: Sequence[int]) -> np.ndarray:
        """
        TODO(student): Simulate expected laser ranges based on the specific particle's map.

        Suggested steps:
        1) Create an empty array to store predicted ranges.
        2) Loop through each beam_idx, calculating the global beam angle.
        3) Use `self.cast_ray_on_map` to simulate the beam's travel length.
           The ray cast stops when it hits a cell with occupancy probability >= self.occ_threshold.
        4) Return the numpy array of predicted ranges.
        """
        # 1
        expected = np.zeros(len(beam_indices), dtype=np.float32)

        # 2
        for i, beam_idx in enumerate(beam_indices):
            angle = particle.theta + scan_msg.angle_min + beam_idx * scan_msg.angle_increment

            # 3
            expected[i] = self.cast_ray_on_map(particle, angle, scan_msg.range_max)

        # 4
        return expected
    
        # raise NotImplementedError("TODO: implement expected_scan_from_map(...)")

    def compute_particle_weight(self, particle: Particle, scan_msg: LaserScan, beam_indices: Sequence[int]) -> float:
        """
        TODO(student): Compare expected and measured scan values to update particle's weight.

        Implement method switching:
        - if sensor_model == "endpoint_likelihood":
              return the result of compute_endpoint_likelihood_weight(...)
        - if sensor_model == "gaussian":
              a) Get expected ranges from `expected_scan_from_map`.
              b) Replace invalid measured ranges with `range_max`.
              c) Compute weight = exp( -(expected - measured)^2 / (2 * gaussian_sigma^2) )
              d) Return product of weights. (Warning: apply a multiplier like 1e3 to avoid numerical underflow).
        - else (basic L2):
              a) Compute L2 norm of the difference vector between measured and expected.
              b) w = 1 / ( norm + 1 + weight_epsilon )
              c) return w
        """
        if self.sensor_model == "endpoint_likelihood":
            return self.compute_endpoint_likelihood_weight(particle, scan_msg, beam_indices)

        expected = self.expected_scan_from_map(particle, scan_msg, beam_indices)

        measured = []
        for i in beam_indices:
            r = scan_msg.ranges[i]
            if math.isnan(r) or r < scan_msg.range_min or r > scan_msg.range_max:
                measured.append(scan_msg.range_max)
            else:
                measured.append(r)

        if self.sensor_model == "gaussian":
            weight = 1.0
            for e, m in zip(expected, measured):
                weight *= math.exp(-((e - m) ** 2) / (2 * self.gaussian_sigma ** 2)) * 1e3
            return weight

        else:
            diff = [e - m for e, m in zip(expected, measured)]
            norm = math.sqrt(sum(d ** 2 for d in diff))
            return 1.0 / (norm + 1 + self.weight_epsilon)

        # raise NotImplementedError("TODO: implement compute_particle_weight(...)")

    def compute_endpoint_likelihood_weight(self, particle: Particle, scan_msg: LaserScan, beam_indices: Sequence[int]) -> float:
        """
        TODO(student): Improvement Method B (Likelihood Field sensor model)

        Purpose: Use endpoint occupancy probability directly to penalize mismatch, avoiding raycasting expected scans.

        Suggested steps:
        1) Iterate through each beam in beam_indices.
        2) Determine the endpoint given the measured range (limit max distance to range_max).
        3) Map the endpoint to grid coordinates. If it's valid, fetch its occupancy probability using `log_odds_cell_to_occupancy`.
           (If out of bounds, assume an unknown probability of 0.5).
        4) Compute the beam probability mixture:
             a) If valid hit: beam_prob = z_hit * occ_prob + z_rand * 0.5
             b) If max range: beam_prob = z_hit * (1.0 - occ_prob) + z_rand * 0.5
        5) Prevent log(0) domain errors by enforcing a max() with self.weight_epsilon.
        6) Accumulate the sum of log(beam_prob) for all valid beams.
        7) Return math.exp( log_prob_sum / count )
        """

        # 1
        log_prob_sum = 0.0
        count = 0

        for beam_idx in beam_indices:
            raw_range = scan_msg.ranges[beam_idx]

            if math.isnan(raw_range) or raw_range < scan_msg.range_min:
                continue

            # 2
            hit = raw_range <= scan_msg.range_max
            r = raw_range if hit else scan_msg.range_max

            angle = particle.theta + scan_msg.angle_min + beam_idx * scan_msg.angle_increment
            x_end = particle.x + r * math.cos(angle)
            y_end = particle.y + r * math.sin(angle)

            # 3
            gx, gy = self.world_to_grid(x_end, y_end)
            if self.is_inside_map(gx, gy):
                occ_prob = self.log_odds_cell_to_occupancy(particle.log_odds_map[gy, gx])
            else:
                occ_prob = 0.5

            # 4
            if hit:
                beam_prob = self.z_hit * occ_prob + self.z_rand * 0.5
            else:
                beam_prob = self.z_hit * (1.0 - occ_prob) + self.z_rand * 0.5

            # 5
            beam_prob = max(beam_prob, self.weight_epsilon)

            # 6
            log_prob_sum += math.log(beam_prob)
            count += 1

        # 7
        if count == 0:
            return self.weight_epsilon

        return math.exp(log_prob_sum / count)

        # raise NotImplementedError("TODO: implement compute_endpoint_likelihood_weight(...)")

    def low_variance_resample(self, particles: Sequence[Particle]) -> List[Particle]:
        """
        TODO(student): Implement Low-Variance (Systematic) Resampling algorithm.

        Algorithm (Thrun et al., Probabilistic Robotics, Table 4.4):
        1) Create a new empty list `new_particles`.
        2) Extract all weights from `particles` into a flat array.
           Normalize the weights so they sum to 1. (If they sum to 0, use uniform distribution).
        3) Generate r = random number between [0, 1/N] where N is number of particles. (Use self.rng.uniform)
        4) Calculate cumulative sum of weights (`c = weights[0]`, then `c = c + weights[i]`).
           (Hint: you can use `np.cumsum(weights)` to do this efficiently).
        5) Initialize `i = 0`.
        6) Loop `m` from 0 to N-1:
             U = r + m/N
             while U > c[i] and i < N-1:
                 i = i + 1
             Copy particles[i] into new_particles.
             **CRITICAL**: You MUST copy the log_odds_map (e.g. `src.log_odds_map.copy()`)
                           otherwise all particles will share the SAME memory map!
             Set the weight of the new copy to 1/N.
        7) Return `new_particles`.
        """

        # 1
        new_particles = []
        N = len(particles)

        # 2
        weights = np.array([p.weight for p in particles], dtype=np.float64)
        total = weights.sum()
        if total == 0.0:
            weights = np.ones(N, dtype=np.float64) / N
        else:
            weights = weights / total

        # 3
        r = self.rng.uniform(0.0, 1.0 / N)

        # 4
        c = np.cumsum(weights)

        # 5
        i = 0

        # 6
        for m in range(N):
            U = r + m / N
            while U > c[i] and i < N - 1:
                i += 1
            src = particles[i]
            new_particles.append(Particle( x=src.x, y=src.y, theta=src.theta, weight=1.0 / N, log_odds_map=src.log_odds_map.copy()))
        
        # 7
        return new_particles
        # raise NotImplementedError("TODO: implement low_variance_resample(...)")

    ######################################################################
    # Helper utilities are provided below.
    ######################################################################
    def normalize_weights(self) -> None:
        weights = np.array([max(0.0, p.weight) for p in self.particles], dtype=np.float64)
        total = float(np.sum(weights))
        if total <= 0.0:
            uniform = 1.0 / float(len(self.particles))
            for p in self.particles:
                p.weight = uniform
            return

        weights /= total
        for i, p in enumerate(self.particles):
            p.weight = float(weights[i])

    def best_particle(self) -> Particle:
        best_idx = int(np.argmax(np.array([p.weight for p in self.particles], dtype=np.float64)))
        return self.particles[best_idx]

    def publish_outputs(self, best_particle: Particle, stamp) -> None:
        map_data = self.log_odds_to_occupancy(best_particle.log_odds_map)
        self.map_pub.publish(self.build_map_msg(map_data, stamp))
        self.particles_pub.publish(self.build_particles_msg(stamp))
        self.best_pose_pub.publish(self.build_pose_stamped(best_particle, stamp))

    def build_map_msg(self, map_2d: np.ndarray, stamp) -> OccupancyGrid:
        msg = OccupancyGrid()
        msg.header.stamp = stamp
        msg.header.frame_id = self.map_frame
        msg.info.map_load_time = self.get_clock().now().to_msg()
        msg.info.resolution = float(self.resolution)
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.x = 0.0
        msg.info.origin.orientation.y = 0.0
        msg.info.origin.orientation.z = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = map_2d.reshape(-1).astype(np.int8).tolist()
        return msg

    def build_particles_msg(self, stamp) -> PoseArray:
        msg = PoseArray()
        msg.header.stamp = stamp
        msg.header.frame_id = self.map_frame
        msg.poses = [self.pose_from_xytheta(p.x, p.y, p.theta) for p in self.particles]
        return msg

    def build_pose_stamped(self, particle: Particle, stamp) -> PoseStamped:
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.map_frame
        msg.pose = self.pose_from_xytheta(particle.x, particle.y, particle.theta)
        return msg

    @staticmethod
    def pose_from_xytheta(x: float, y: float, theta: float) -> Pose:
        pose = Pose()
        pose.position.x = x
        pose.position.y = y
        pose.position.z = 0.0
        half = 0.5 * theta
        pose.orientation.x = 0.0
        pose.orientation.y = 0.0
        pose.orientation.z = math.sin(half)
        pose.orientation.w = math.cos(half)
        return pose

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(math.floor((x - self.origin_x) / self.resolution))
        gy = int(math.floor((y - self.origin_y) / self.resolution))
        return gx, gy

    def is_inside_map(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.width and 0 <= gy < self.height
    
    def cast_ray_on_map(self, particle: Particle, angle: float, range_max: float) -> float:
        s = 0.0
        while s <= range_max:
            wx = particle.x + s * math.cos(angle)
            wy = particle.y + s * math.sin(angle)
            gx, gy = self.world_to_grid(wx, wy)
            if self.is_inside_map(gx, gy):
                log_odds = particle.log_odds_map[gy, gx]
                occ_prob = 1.0 / (1.0 + math.exp(-log_odds))
                if occ_prob * 100.0 >= self.occ_threshold:
                    return s
            s += self.ray_step_m
        return range_max

    @staticmethod
    def bresenham(start: Tuple[int, int], end: Tuple[int, int]) -> List[Tuple[int, int]]:
        x0, y0 = start
        x1, y1 = end
        points: List[Tuple[int, int]] = []

        dx = abs(x1 - x0)
        sx = 1 if x0 < x1 else -1
        dy = -abs(y1 - y0)
        sy = 1 if y0 < y1 else -1
        err = dx + dy

        while True:
            points.append((x0, y0))
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
        return points

    @staticmethod
    def valid_range(range_value: float, range_min: float, range_max: float) -> bool:
        return np.isfinite(range_value) and (range_min <= range_value <= range_max)

    @staticmethod
    def log_odds_to_occupancy(log_odds_map: np.ndarray) -> np.ndarray:
        prob_map = 1.0 / (1.0 + np.exp(-log_odds_map))
        return np.clip(np.rint(prob_map * 100.0), 0, 100).astype(np.int8)

    @staticmethod
    def log_odds_cell_to_occupancy(log_odds_value: float) -> float:
        prob = 1.0 / (1.0 + math.exp(-float(log_odds_value)))
        return 100.0 * prob

    @staticmethod
    def get_yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    def extract_pose(self, odom_msg: Odometry) -> Tuple[float, float, float]:
        pose = odom_msg.pose.pose
        yaw = self.get_yaw_from_quaternion(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        return pose.position.x, pose.position.y, yaw

    @staticmethod
    def wrap_angle(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FastSlamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
