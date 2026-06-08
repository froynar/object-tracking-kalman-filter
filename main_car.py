import argparse
import numpy as np
import data_generate_car as dgc
import unscented_kalman_filter as kf


def normalize_angle(angle_rad):
    return (angle_rad + np.pi) % (2.0 * np.pi) - np.pi


def h_speedometer(state):
    """Speedometer measurement model: z = [sqrt(vx^2 + vy^2)]."""
    return np.array([np.hypot(state[2], state[3])], dtype=float)


def h_gps_position(state):
    """GPS position measurement model: z = [x, y]."""
    return np.array([state[0], state[1]], dtype=float)


def h_nhc(state):
    """
    Non-Holonomic Constraint (NHC): a normal road car has near-zero lateral
    velocity in its body frame.
    """
    vx, vy, theta = state[2], state[3], state[4]
    return np.array([-vx * np.sin(theta) + vy * np.cos(theta)], dtype=float)


def compute_position_rmse(x_est, y_est, x_true, y_true, mask=None):
    if mask is None:
        mask = np.ones_like(x_est, dtype=bool)
    if not np.any(mask):
        return np.nan
    dx = x_est[mask] - x_true[mask]
    dy = y_est[mask] - y_true[mask]
    return np.sqrt(np.mean(dx**2 + dy**2))


def run_demo(plot=True):
    # 1) Scenario config in code: no extra file needed.
    dt = 0.0005
    vehicle_config = {
        "max_speed": 16.0,
        "max_accel": 2.2,
        "max_brake": 4.0,
        "max_steer_deg": 30.0,
        "max_steer_rate_deg_s": 90.0,
        "lookahead_base": 5.0,
        "lookahead_time": 0.8,
        "speed_time_constant": 1.4,
    }
    sensor_config = {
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

    trajectory = dgc.generate_vehicle_trajectory(
        total_time=28.0,
        dt=dt,
        v0=6.0,
        theta0=np.deg2rad(8.0),
        vehicle_config=vehicle_config,
    )
    sensors = dgc.simulate_vehicle_sensors(
        trajectory,
        seed=42,
        sensor_config=sensor_config,
    )

    t = trajectory["t"]
    n = len(t)

    # 2) Initialize UKF 5-state: [x, y, vx, vy, theta].
    theta0 = trajectory["theta_true"][0]
    first_speed = sensors["speedometer_v"][0]
    if np.isnan(first_speed):
        first_speed = trajectory["v_true"][0]

    x0 = trajectory["x_true"][0] if np.isnan(sensors["gps_x"][0]) else sensors["gps_x"][0]
    y0 = trajectory["y_true"][0] if np.isnan(sensors["gps_y"][0]) else sensors["gps_y"][0]
    vx0 = first_speed * np.cos(theta0)
    vy0 = first_speed * np.sin(theta0)

    x_est, P, W_m, W_c, lambda_ = kf.ukf_init(x0, y0, vx0, vy0, theta0=theta0)

    # Q and NHC are scaled by dt so the tuning is stable when dt changes.
    dt_ref = 0.05
    Q_per_s = np.diag([0.08, 0.08, 0.45, 0.45, 0.02]) / dt_ref

    R_speed = np.array([[sensors["speed_std"] ** 2]], dtype=float)
    R_gps = np.diag([sensors["gps_std"] ** 2, sensors["gps_std"] ** 2])
    nhc_var_s = 0.07 ** 2 * dt_ref
    gps_gate_m = 12.0

    est_x = np.zeros(n)
    est_y = np.zeros(n)
    est_v = np.zeros(n)
    est_theta = np.zeros(n)
    gps_rejected = np.zeros(n, dtype=bool)

    last_gyro_wz = 0.0

    # 3) UKF loop with multi-rate sensors.
    for i in range(n):
        dt_step = dt if i == 0 else (t[i] - t[i - 1])

        if sensors["gyro_available"][i] and np.isfinite(sensors["gyro_wz"][i]):
            last_gyro_wz = sensors["gyro_wz"][i]

        def f_with_gyro(sigma, local_dt, wz=last_gyro_wz):
            return kf.rk4_car_step(sigma, local_dt, wz)

        Q = Q_per_s * dt_step
        x_est, P = kf.ukf_predict(
            x_est,
            P,
            W_m,
            W_c,
            lambda_,
            dt_step,
            Q,
            f_func=f_with_gyro,
        )

        if sensors["speed_available"][i] and np.isfinite(sensors["speedometer_v"][i]):
            z_speed = np.array([sensors["speedometer_v"][i]], dtype=float)
            x_est, P = kf.ukf_update(
                x_est,
                P,
                W_m,
                W_c,
                lambda_,
                z_speed,
                R_speed,
                h_func=h_speedometer,
            )

        # NHC is a soft physical constraint, not a real sensor.
        z_nhc = np.array([0.0], dtype=float)
        R_nhc = np.array([[nhc_var_s / dt_step]], dtype=float)
        x_est, P = kf.ukf_update(
            x_est,
            P,
            W_m,
            W_c,
            lambda_,
            z_nhc,
            R_nhc,
            h_func=h_nhc,
        )

        if sensors["gps_available"][i]:
            z_gps = np.array([sensors["gps_x"][i], sensors["gps_y"][i]], dtype=float)
            innovation_norm = np.linalg.norm(z_gps - h_gps_position(x_est))
            if innovation_norm <= gps_gate_m:
                x_est, P = kf.ukf_update(
                    x_est,
                    P,
                    W_m,
                    W_c,
                    lambda_,
                    z_gps,
                    R_gps,
                    h_func=h_gps_position,
                )
            else:
                gps_rejected[i] = True

        x_est[4] = normalize_angle(x_est[4])

        est_x[i] = x_est[0]
        est_y[i] = x_est[1]
        est_v[i] = np.hypot(x_est[2], x_est[3])
        est_theta[i] = x_est[4]

    # 4) Evaluation.
    tunnel_mask = (t >= sensors["tunnel_start_s"]) & (t <= sensors["tunnel_end_s"])
    outside_tunnel_mask = ~tunnel_mask

    rmse_all = compute_position_rmse(est_x, est_y, trajectory["x_true"], trajectory["y_true"])
    rmse_tunnel = compute_position_rmse(
        est_x,
        est_y,
        trajectory["x_true"],
        trajectory["y_true"],
        mask=tunnel_mask,
    )
    rmse_outside = compute_position_rmse(
        est_x,
        est_y,
        trajectory["x_true"],
        trajectory["y_true"],
        mask=outside_tunnel_mask,
    )
    speed_rmse = np.sqrt(np.mean((est_v - trajectory["v_true"]) ** 2))
    heading_error = normalize_angle(est_theta - trajectory["theta_true"])
    heading_rmse = np.sqrt(np.mean(heading_error**2))

    print(f"RMSE vi tri toan bo: {rmse_all:.3f} m")
    print(f"RMSE vi tri trong tunnel: {rmse_tunnel:.3f} m")
    print(f"RMSE vi tri ngoai tunnel: {rmse_outside:.3f} m")
    print(f"RMSE toc do: {speed_rmse:.3f} m/s")
    print(f"RMSE heading: {heading_rmse:.3f} rad")
    print(
        "So mau sensor: "
        f"gyro={np.sum(sensors['gyro_available'])}, "
        f"speed={np.sum(sensors['speed_available'])}, "
        f"gps={np.sum(sensors['gps_available'])}"
    )
    print(f"GPS outlier sinh ra: {np.sum(sensors['gps_outlier'])}")
    print(f"GPS bi gate bo qua: {np.sum(gps_rejected)}")

    if not plot:
        return

    # 5) Visualization. Import lazily so --no-plot works without matplotlib.
    import matplotlib.pyplot as plt

    gps_ok = sensors["gps_available"]
    gps_outlier = sensors["gps_outlier"]

    plt.figure(figsize=(10, 6))
    plt.plot(trajectory["route_x"], trajectory["route_y"], color="black", linewidth=1, alpha=0.35, label="Route")
    plt.plot(trajectory["x_true"], trajectory["y_true"], color="green", linewidth=2, label="True trajectory")
    plt.plot(est_x, est_y, color="darkorange", linewidth=2, label="UKF estimate")
    plt.scatter(sensors["gps_x"][gps_ok], sensors["gps_y"][gps_ok], s=12, color="steelblue", alpha=0.45, label="GPS")
    plt.scatter(
        sensors["gps_x"][gps_outlier],
        sensors["gps_y"][gps_outlier],
        s=30,
        color="purple",
        alpha=0.7,
        label="GPS outlier",
    )
    plt.scatter(
        trajectory["x_true"][tunnel_mask],
        trajectory["y_true"][tunnel_mask],
        s=8,
        color="crimson",
        alpha=0.45,
        label="Tunnel segment",
    )
    plt.title("Vehicle tracking with realistic generated car data")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(t, trajectory["v_true"], color="green", linewidth=2, label="True speed")
    plt.scatter(
        t[sensors["speed_available"]],
        sensors["speedometer_v"][sensors["speed_available"]],
        s=8,
        color="gray",
        alpha=0.7,
        label="Speedometer samples",
    )
    plt.plot(t, est_v, color="darkorange", linewidth=2, label="UKF speed")
    plt.axvspan(sensors["tunnel_start_s"], sensors["tunnel_end_s"], color="crimson", alpha=0.12, label="GPS outage")
    plt.title("Speed tracking")
    plt.xlabel("Time (s)")
    plt.ylabel("Speed (m/s)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(t, trajectory["theta_true"], color="green", linewidth=2, label="True theta")
    plt.plot(t, est_theta, color="darkorange", linewidth=2, label="UKF theta")
    plt.axvspan(sensors["tunnel_start_s"], sensors["tunnel_end_s"], color="crimson", alpha=0.12, label="GPS outage")
    plt.title("Heading tracking")
    plt.xlabel("Time (s)")
    plt.ylabel("Theta (rad)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(description="UKF demo for vehicle tracking with realistic generated car data")
    parser.add_argument("--no-plot", action="store_true", help="Run simulation without opening plot windows")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_demo(plot=not args.no_plot)
