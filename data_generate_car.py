import numpy as np


def normalize_angle(angle_rad):
    """Normalize angle to [-pi, pi]."""
    return (angle_rad + np.pi) % (2.0 * np.pi) - np.pi


def clamp(value, min_value, max_value):
    return min(max(value, min_value), max_value)


def yaw_rate_from_steering(speed, steering_angle, wheelbase):
    """
    Kinematic bicycle yaw rate:
        omega_z = v / L * tan(delta)
    """
    return (speed / wheelbase) * np.tan(steering_angle)


def vehicle_state_derivative(state, a_long, steering_angle, wheelbase):
    """
    Vehicle state:
        state = [x, y, v, theta]

    Motion model:
        x_dot     = v * cos(theta)
        y_dot     = v * sin(theta)
        v_dot     = a_long
        theta_dot = v / L * tan(delta)
    """
    _, _, v, theta = state
    omega_z = yaw_rate_from_steering(v, steering_angle, wheelbase)

    return np.array(
        [
            v * np.cos(theta),
            v * np.sin(theta),
            a_long,
            omega_z,
        ],
        dtype=float,
    )


def rk4_vehicle_step(state, dt, a_long, steering_angle, wheelbase):
    """Integrate one vehicle step with RK4."""

    def f(s):
        return vehicle_state_derivative(s, a_long, steering_angle, wheelbase)

    k1 = dt * f(state)
    k2 = dt * f(state + 0.5 * k1)
    k3 = dt * f(state + 0.5 * k2)
    k4 = dt * f(state + k3)

    next_state = state + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    next_state[2] = max(0.0, next_state[2])
    next_state[3] = normalize_angle(next_state[3])
    return next_state


def default_control_profile(t):
    """
    Simple fallback control profile.

    Returns:
        a_long (m/s^2), steering_angle (rad)
    """
    if t < 6.0:
        a_long = 1.0
        steering_deg = 2.0 * np.sin(0.5 * t)
    elif t < 12.0:
        a_long = 0.0
        steering_deg = 6.0
    elif t < 18.0:
        a_long = -0.2
        steering_deg = -5.0
    else:
        a_long = 0.2
        steering_deg = 3.0 * np.sin(0.35 * t)

    return a_long, np.deg2rad(steering_deg)


DEFAULT_VEHICLE_CONFIG = {
    "max_speed": 16.0,               # m/s, about 58 km/h
    "max_accel": 2.2,               # m/s^2
    "max_brake": 4.0,               # m/s^2
    "max_steer_deg": 30.0,          # front wheel angle
    "max_steer_rate_deg_s": 90.0,   # steering actuator rate
    "lookahead_base": 5.0,          # m
    "lookahead_time": 0.8,          # s
    "speed_time_constant": 1.4,     # s
}


DEFAULT_SENSOR_CONFIG = {
    "gyro_rate_hz": 100.0,
    "speed_rate_hz": 20.0,
    "gps_rate_hz": 2.0,
    "gyro_std": 0.02,
    "speed_std": 0.25,
    "gps_std": 1.5,
    "gyro_bias": 0.004,
    "speed_bias": 0.10,
    "speed_scale_error": 0.005,
    "gps_bias_xy": (0.6, -0.4),
    "gyro_drift_std_per_sqrt_s": 0.0015,
    "speed_drift_std_per_sqrt_s": 0.015,
    "gps_drift_std_per_sqrt_s": 0.06,
    "gps_outlier_prob": 0.08,
    "gps_outlier_std": 8.0,
    "gps_random_dropout_prob": 0.03,
    "tunnel_start_s": 10.0,
    "tunnel_end_s": 18.0,
}


def default_route_waypoints():
    """
    Waypoints are [x, y, target_speed_mps].

    The route intentionally has straight parts, curves, slowing before turns,
    and speed-up sections. That gives the filter more realistic data than a
    few fixed time-based control commands.
    """
    return np.array(
        [
            [0.0, 0.0, 6.0],
            [35.0, 5.0, 11.0],
            [70.0, 22.0, 9.0],
            [95.0, 50.0, 6.5],
            [125.0, 58.0, 12.0],
            [160.0, 35.0, 10.0],
            [190.0, 18.0, 7.0],
            [220.0, 28.0, 11.0],
        ],
        dtype=float,
    )


def _catmull_rom_point(p0, p1, p2, p3, u):
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )


def generate_route_from_waypoints(waypoints=None, samples_per_segment=35):
    """
    Create a smooth route from waypoints using a small Catmull-Rom spline.

    Returns:
        dict with x, y, target_speed, and cumulative distance s.
    """
    if waypoints is None:
        waypoints = default_route_waypoints()

    waypoints = np.asarray(waypoints, dtype=float)
    if waypoints.ndim != 2 or waypoints.shape[1] != 3:
        raise ValueError("waypoints must have shape (n, 3): [x, y, target_speed]")
    if len(waypoints) < 2:
        raise ValueError("at least two waypoints are required")

    points_xy = waypoints[:, :2]
    speeds = waypoints[:, 2]
    padded_xy = np.vstack([points_xy[0], points_xy, points_xy[-1]])

    route_xy = []
    route_speed = []
    for seg_idx in range(len(points_xy) - 1):
        p0 = padded_xy[seg_idx]
        p1 = padded_xy[seg_idx + 1]
        p2 = padded_xy[seg_idx + 2]
        p3 = padded_xy[seg_idx + 3]

        for j in range(samples_per_segment):
            u = j / float(samples_per_segment)
            route_xy.append(_catmull_rom_point(p0, p1, p2, p3, u))
            route_speed.append((1.0 - u) * speeds[seg_idx] + u * speeds[seg_idx + 1])

    route_xy.append(points_xy[-1])
    route_speed.append(speeds[-1])

    route_xy = np.asarray(route_xy, dtype=float)
    route_speed = np.asarray(route_speed, dtype=float)
    ds = np.hypot(np.diff(route_xy[:, 0]), np.diff(route_xy[:, 1]))
    route_s = np.concatenate([[0.0], np.cumsum(ds)])

    return {
        "x": route_xy[:, 0],
        "y": route_xy[:, 1],
        "target_speed": route_speed,
        "s": route_s,
    }


def _route_following_control(state, route, previous_steering, dt, wheelbase, config):
    x, y, v, theta = state

    dx = route["x"] - x
    dy = route["y"] - y
    nearest_idx = int(np.argmin(dx * dx + dy * dy))

    lookahead = config["lookahead_base"] + config["lookahead_time"] * v
    target_s = route["s"][nearest_idx] + lookahead
    target_idx = int(np.searchsorted(route["s"], target_s, side="left"))
    target_idx = min(target_idx, len(route["x"]) - 1)

    target_dx = route["x"][target_idx] - x
    target_dy = route["y"][target_idx] - y
    target_distance = max(np.hypot(target_dx, target_dy), 1e-6)
    target_heading = np.arctan2(target_dy, target_dx)
    heading_error = normalize_angle(target_heading - theta)

    desired_steering = np.arctan2(2.0 * wheelbase * np.sin(heading_error), target_distance)
    max_steer = np.deg2rad(config["max_steer_deg"])
    desired_steering = clamp(desired_steering, -max_steer, max_steer)

    max_delta_steer = np.deg2rad(config["max_steer_rate_deg_s"]) * dt
    steering_change = clamp(
        desired_steering - previous_steering,
        -max_delta_steer,
        max_delta_steer,
    )
    steering = previous_steering + steering_change

    target_speed = min(route["target_speed"][target_idx], config["max_speed"])
    a_long = (target_speed - v) / config["speed_time_constant"]
    a_long = clamp(a_long, -config["max_brake"], config["max_accel"])

    if v > config["max_speed"]:
        a_long = min(a_long, -0.5 * config["max_brake"])

    return a_long, steering, nearest_idx, target_idx


def _limit_control(a_long, steering, previous_steering, dt, config):
    a_long = clamp(a_long, -config["max_brake"], config["max_accel"])

    max_steer = np.deg2rad(config["max_steer_deg"])
    steering = clamp(steering, -max_steer, max_steer)

    max_delta_steer = np.deg2rad(config["max_steer_rate_deg_s"]) * dt
    steering_change = clamp(steering - previous_steering, -max_delta_steer, max_delta_steer)
    return a_long, previous_steering + steering_change


def generate_vehicle_trajectory(
    total_time=28.0,
    dt=0.01,
    x0=0.0,
    y0=0.0,
    v0=6.0,
    theta0=0.0,
    wheelbase=2.7,
    control_profile=None,
    route_waypoints=None,
    vehicle_config=None,
):
    """
    Generate ground truth vehicle trajectory.

    By default this uses a smooth waypoint route and a simple pure-pursuit
    controller. If control_profile is provided, the old time-based behavior is
    still available, but acceleration and steering are limited physically.
    """
    config = dict(DEFAULT_VEHICLE_CONFIG)
    if vehicle_config:
        config.update(vehicle_config)

    route = generate_route_from_waypoints(route_waypoints)

    num_steps = int(np.floor(total_time / dt)) + 1
    t = np.linspace(0.0, total_time, num_steps)

    state = np.array([x0, y0, min(v0, config["max_speed"]), theta0], dtype=float)
    previous_steering = 0.0

    x_true = np.zeros(num_steps)
    y_true = np.zeros(num_steps)
    v_true = np.zeros(num_steps)
    theta_true = np.zeros(num_steps)
    vx_true = np.zeros(num_steps)
    vy_true = np.zeros(num_steps)
    omega_true = np.zeros(num_steps)
    a_long_true = np.zeros(num_steps)
    steering_true = np.zeros(num_steps)
    route_nearest_idx = np.zeros(num_steps, dtype=int)
    route_target_idx = np.zeros(num_steps, dtype=int)

    for i, ti in enumerate(t):
        if control_profile is None:
            a_long, steering, nearest_idx, target_idx = _route_following_control(
                state,
                route,
                previous_steering,
                dt,
                wheelbase,
                config,
            )
        else:
            a_long, steering = control_profile(ti)
            a_long, steering = _limit_control(a_long, steering, previous_steering, dt, config)
            nearest_idx = 0
            target_idx = 0

        previous_steering = steering

        x_true[i] = state[0]
        y_true[i] = state[1]
        v_true[i] = state[2]
        theta_true[i] = state[3]
        vx_true[i] = state[2] * np.cos(state[3])
        vy_true[i] = state[2] * np.sin(state[3])
        omega_true[i] = yaw_rate_from_steering(state[2], steering, wheelbase)
        a_long_true[i] = a_long
        steering_true[i] = steering
        route_nearest_idx[i] = nearest_idx
        route_target_idx[i] = target_idx

        if i < num_steps - 1:
            state = rk4_vehicle_step(state, dt, a_long, steering, wheelbase)

    return {
        "t": t,
        "x_true": x_true,
        "y_true": y_true,
        "v_true": v_true,
        "theta_true": theta_true,
        "vx_true": vx_true,
        "vy_true": vy_true,
        "omega_true": omega_true,
        "a_long_true": a_long_true,
        "steering_true": steering_true,
        "wheelbase": wheelbase,
        "route_x": route["x"],
        "route_y": route["y"],
        "route_target_speed": route["target_speed"],
        "route_nearest_idx": route_nearest_idx,
        "route_target_idx": route_target_idx,
        "vehicle_config": config,
    }


def _sample_mask(t, rate_hz):
    if rate_hz is None or rate_hz <= 0:
        return np.ones_like(t, dtype=bool)

    period = 1.0 / rate_hz
    mask = np.zeros_like(t, dtype=bool)
    next_sample_t = t[0]
    tolerance = 0.5 * np.min(np.diff(t)) if len(t) > 1 else 1e-9

    for i, ti in enumerate(t):
        if ti + tolerance >= next_sample_t:
            mask[i] = True
            while next_sample_t <= ti + tolerance:
                next_sample_t += period

    return mask


def _random_walk(rng, n, dt, std_per_sqrt_s):
    if std_per_sqrt_s <= 0.0:
        return np.zeros(n)
    step_std = std_per_sqrt_s * np.sqrt(dt)
    return np.cumsum(rng.normal(0.0, step_std, size=n))


def simulate_vehicle_sensors(
    trajectory,
    gyro_std=None,
    speed_std=None,
    gps_std=None,
    tunnel_start_s=None,
    tunnel_end_s=None,
    seed=42,
    sensor_config=None,
):
    """
    Simulate realistic-enough vehicle sensors.

    Added effects:
    - different sensor rates and timestamps
    - constant bias and random-walk drift
    - GPS tunnel loss, random dropout, and outliers
    """
    config = dict(DEFAULT_SENSOR_CONFIG)
    if sensor_config:
        config.update(sensor_config)
    if gyro_std is not None:
        config["gyro_std"] = gyro_std
    if speed_std is not None:
        config["speed_std"] = speed_std
    if gps_std is not None:
        config["gps_std"] = gps_std
    if tunnel_start_s is not None:
        config["tunnel_start_s"] = tunnel_start_s
    if tunnel_end_s is not None:
        config["tunnel_end_s"] = tunnel_end_s

    t = trajectory["t"]
    n = len(t)
    dt = np.median(np.diff(t)) if n > 1 else 0.01
    rng = np.random.default_rng(seed)

    gyro_available = _sample_mask(t, config["gyro_rate_hz"])
    speed_available = _sample_mask(t, config["speed_rate_hz"])
    gps_sample = _sample_mask(t, config["gps_rate_hz"])

    gyro_drift = _random_walk(rng, n, dt, config["gyro_drift_std_per_sqrt_s"])
    speed_drift = _random_walk(rng, n, dt, config["speed_drift_std_per_sqrt_s"])
    gps_drift_x = _random_walk(rng, n, dt, config["gps_drift_std_per_sqrt_s"])
    gps_drift_y = _random_walk(rng, n, dt, config["gps_drift_std_per_sqrt_s"])

    gyro_full = (
        trajectory["omega_true"]
        + config["gyro_bias"]
        + gyro_drift
        + rng.normal(0.0, config["gyro_std"], size=n)
    )

    speed_full = (
        trajectory["v_true"] * (1.0 + config["speed_scale_error"])
        + config["speed_bias"]
        + speed_drift
        + rng.normal(0.0, config["speed_std"], size=n)
    )
    speed_full = np.maximum(speed_full, 0.0)

    gps_bias_x, gps_bias_y = config["gps_bias_xy"]
    gps_x_full = (
        trajectory["x_true"]
        + gps_bias_x
        + gps_drift_x
        + rng.normal(0.0, config["gps_std"], size=n)
    )
    gps_y_full = (
        trajectory["y_true"]
        + gps_bias_y
        + gps_drift_y
        + rng.normal(0.0, config["gps_std"], size=n)
    )

    in_tunnel = (t >= config["tunnel_start_s"]) & (t <= config["tunnel_end_s"])
    random_dropout = rng.random(n) < config["gps_random_dropout_prob"]
    gps_available = gps_sample & (~in_tunnel) & (~random_dropout)

    gps_outlier = gps_available & (rng.random(n) < config["gps_outlier_prob"])
    gps_x_full[gps_outlier] += rng.normal(0.0, config["gps_outlier_std"], size=np.sum(gps_outlier))
    gps_y_full[gps_outlier] += rng.normal(0.0, config["gps_outlier_std"], size=np.sum(gps_outlier))

    gyro_wz = np.full(n, np.nan)
    speedometer_v = np.full(n, np.nan)
    gps_x = np.full(n, np.nan)
    gps_y = np.full(n, np.nan)

    gyro_wz[gyro_available] = gyro_full[gyro_available]
    speedometer_v[speed_available] = speed_full[speed_available]
    gps_x[gps_available] = gps_x_full[gps_available]
    gps_y[gps_available] = gps_y_full[gps_available]

    return {
        "gyro_wz": gyro_wz,
        "speedometer_v": speedometer_v,
        "gps_x": gps_x,
        "gps_y": gps_y,
        "gyro_available": gyro_available,
        "speed_available": speed_available,
        "gps_available": gps_available,
        "gps_sample": gps_sample,
        "gps_outlier": gps_outlier,
        "gps_dropout": gps_sample & (~gps_available),
        "gyro_t": t[gyro_available],
        "speed_t": t[speed_available],
        "gps_t": t[gps_available],
        "gyro_std": config["gyro_std"],
        "speed_std": config["speed_std"],
        "gps_std": config["gps_std"],
        "tunnel_start_s": config["tunnel_start_s"],
        "tunnel_end_s": config["tunnel_end_s"],
        "sensor_config": config,
    }


if __name__ == "__main__":
    traj = generate_vehicle_trajectory()
    sensors = simulate_vehicle_sensors(traj)

    print(f"So mau trajectory: {len(traj['t'])}")
    print(f"Thoi gian tong: {traj['t'][-1]:.2f} s")
    print(f"Van toc cuoi: {traj['v_true'][-1]:.2f} m/s")
    print(f"So mau gyro: {np.sum(sensors['gyro_available'])}")
    print(f"So mau speedometer: {np.sum(sensors['speed_available'])}")
    print(f"So mau GPS hop le: {np.sum(sensors['gps_available'])}")
    print(f"So GPS outlier: {np.sum(sensors['gps_outlier'])}")
