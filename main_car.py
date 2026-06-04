import argparse
import matplotlib.pyplot as plt
import numpy as np
import data_generate_car as dgc
import unscented_kalman_filter as kf


def normalize_angle(angle_rad):
    return (angle_rad + np.pi) % (2.0 * np.pi) - np.pi


def h_speedometer(state):
    """Measurement model cho speedometer: z = [sqrt(vx^2 + vy^2)]."""
    return np.array([np.hypot(state[2], state[3])], dtype=float)


def h_gps_position(state):
    """Measurement model cho GPS vị trí: z = [x, y]."""
    return np.array([state[0], state[1]], dtype=float)


def h_nhc(state):
    """
    Non-Holonomic Constraint (NHC): xe không thể trượt ngang.

    Vận tốc vuông góc với hướng xe trong hệ tọa độ xe phải = 0:
        v_perp = -vx * sin(theta) + vy * cos(theta) = 0

    Đây là pseudo-measurement miễn phí (không cần thêm cảm biến),
    chỉ dựa trên tính chất vật lý của xe.
    """
    vx, vy, theta = state[2], state[3], state[4]
    return np.array([-vx * np.sin(theta) + vy * np.cos(theta)], dtype=float)


def compute_position_rmse(x_est, y_est, x_true, y_true, mask=None):
    if mask is None:
        mask = np.ones_like(x_est, dtype=bool)
    dx = x_est[mask] - x_true[mask]
    dy = y_est[mask] - y_true[mask]
    return np.sqrt(np.mean(dx**2 + dy**2))


def run_demo(plot=True):
    # 1) Sinh quỹ đạo thật + dữ liệu cảm biến
    dt = 0.001
    trajectory = dgc.generate_vehicle_trajectory(total_time=28.0, dt=dt, v0=6.0, theta0=np.deg2rad(8.0))
    sensors = dgc.simulate_vehicle_sensors(
        trajectory,
        gyro_std=0.02,
        speed_std=0.25,
        gps_std=1.5,
        tunnel_start_s=10.0,
        tunnel_end_s=18.0,
        seed=42,
    )

    t = trajectory["t"]
    n = len(t)

    # 2) Khởi tạo UKF 5-state: [x, y, vx, vy, theta]
    theta0 = trajectory["theta_true"][0]
    v0 = sensors["speedometer_v"][0]
    x0 = trajectory["x_true"][0] if np.isnan(sensors["gps_x"][0]) else sensors["gps_x"][0]
    y0 = trajectory["y_true"][0] if np.isnan(sensors["gps_y"][0]) else sensors["gps_y"][0]
    vx0 = v0 * np.cos(theta0)
    vy0 = v0 * np.sin(theta0)

    x_est, P, W_m, W_c, lambda_ = kf.ukf_init(x0, y0, vx0, vy0, theta0=theta0)

    # Q và NHC được định nghĩa theo đơn vị /giây để bất biến với dt:
    #   Q_step     = Q_per_s  × dt        → mỗi giây cộng đúng Q_per_s vào P
    #   R_nhc_step = nhc_var_s / dt       → nhiều bước/giây thì mỗi bước yếu hơn,
    #                                        tổng thông tin NHC mỗi giây không đổi
    # Giá trị được tune ở dt_ref=0.05 → Q_per_s = Q_tuned / dt_ref
    _dt_ref = 0.05
    Q_per_s = np.diag([0.05, 0.05, 0.30, 0.30, 0.01]) / _dt_ref

    # Nhiễu đo lường (sensor vật lý — không scale theo dt)
    R_speed = np.array([[sensors["speed_std"] ** 2]], dtype=float)
    R_gps = np.diag([sensors["gps_std"] ** 2, sensors["gps_std"] ** 2])
    # NHC: σ² per giây = 0.05² × dt_ref (tương đương R=0.0025 tại dt_ref)
    _nhc_var_s = 0.05 ** 2 * _dt_ref

    est_x = np.zeros(n)
    est_y = np.zeros(n)
    est_v = np.zeros(n)
    est_theta = np.zeros(n)

    # 3) Vòng lặp UKF
    for i in range(n):
        dt_step = dt if i == 0 else (t[i] - t[i - 1])

        wz_i = sensors["gyro_wz"][i]

        def f_with_gyro(sigma, local_dt, wz=wz_i):
            return kf.rk4_car_step(sigma, local_dt, wz)

        # Scale Q và R_nhc theo dt_step để bất biến với bước thời gian
        Q = Q_per_s * dt_step

        # Predict dùng gyro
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

        # Update 1: speedometer (luôn có)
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

        # Update 2: NHC — luôn áp dụng, không cần thêm cảm biến
        # z = 0 vì xe không trượt ngang; R_nhc scale 1/dt để tổng thông tin/giây không đổi
        z_nhc = np.array([0.0], dtype=float)
        R_nhc = np.array([[_nhc_var_s / dt_step]], dtype=float)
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

        # Update 3: GPS chỉ khi còn tín hiệu
        if sensors["gps_available"][i]:
            z_gps = np.array([sensors["gps_x"][i], sensors["gps_y"][i]], dtype=float)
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

        x_est[4] = normalize_angle(x_est[4])

        est_x[i] = x_est[0]
        est_y[i] = x_est[1]
        est_v[i] = np.hypot(x_est[2], x_est[3])
        est_theta[i] = x_est[4]

    # 4) Đánh giá sai số
    gps_loss_mask = ~sensors["gps_available"]
    gps_ok_mask = sensors["gps_available"]

    rmse_all = compute_position_rmse(est_x, est_y, trajectory["x_true"], trajectory["y_true"])
    rmse_tunnel = compute_position_rmse(est_x, est_y, trajectory["x_true"], trajectory["y_true"], mask=gps_loss_mask)
    rmse_outside = compute_position_rmse(est_x, est_y, trajectory["x_true"], trajectory["y_true"], mask=gps_ok_mask)

    print(f"RMSE vi tri toan bo: {rmse_all:.3f} m")
    print(f"RMSE vi tri trong ham (mat GPS): {rmse_tunnel:.3f} m")
    print(f"RMSE vi tri ngoai ham: {rmse_outside:.3f} m")

    if not plot:
        return

    # 5) Visualization
    plt.figure(figsize=(10, 6))
    plt.plot(trajectory["x_true"], trajectory["y_true"], color="green", linewidth=2, label="True trajectory")
    plt.plot(est_x, est_y, color="darkorange", linewidth=2, label="UKF estimate")
    plt.scatter(sensors["gps_x"], sensors["gps_y"], s=10, color="steelblue", alpha=0.4, label="GPS measurements")
    plt.scatter(
        trajectory["x_true"][gps_loss_mask],
        trajectory["y_true"][gps_loss_mask],
        s=8,
        color="crimson",
        alpha=0.5,
        label="Tunnel segment (GPS lost)",
    )
    plt.title("Vehicle tracking with UKF (gyro + speedometer, intermittent GPS)")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(t, trajectory["v_true"], color="green", linewidth=2, label="True speed")
    plt.plot(t, sensors["speedometer_v"], color="gray", linewidth=1, alpha=0.7, label="Speedometer")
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
    parser = argparse.ArgumentParser(description="UKF demo for vehicle tracking with gyro + speedometer")
    parser.add_argument("--no-plot", action="store_true", help="Run simulation without opening plot windows")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_demo(plot=not args.no_plot)
