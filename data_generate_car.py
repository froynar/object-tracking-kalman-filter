import numpy as np


def normalize_angle(angle_rad):
    """Đưa góc về khoảng [-pi, pi]."""
    return (angle_rad + np.pi) % (2.0 * np.pi) - np.pi


def yaw_rate_from_steering(speed, steering_angle, wheelbase):
    """
    Tính vận tốc quay thân xe quanh trục z (omega_z).

    Mô hình xe đạp động học (kinematic bicycle):
        omega_z = v / L * tan(delta)

    Trong đó:
        v      : tốc độ dọc xe (m/s)
        L      : chiều dài cơ sở (m)
        delta  : góc lái bánh trước (rad)
    """
    return (speed / wheelbase) * np.tan(steering_angle)


def vehicle_state_derivative(state, a_long, steering_angle, wheelbase):
    """
    Đạo hàm trạng thái xe theo mô hình vật lý đơn giản.

    Trạng thái:
        state = [x, y, v, theta]

    Phương trình chuyển động:
        x_dot     = v * cos(theta)
        y_dot     = v * sin(theta)
        v_dot     = a_long
        theta_dot = v / L * tan(delta)

    Trả về:
        [x_dot, y_dot, v_dot, theta_dot]
    """
    x, y, v, theta = state
    omega_z = yaw_rate_from_steering(v, steering_angle, wheelbase)

    x_dot = v * np.cos(theta)
    y_dot = v * np.sin(theta)
    v_dot = a_long
    theta_dot = omega_z

    return np.array([x_dot, y_dot, v_dot, theta_dot], dtype=float)


def rk4_vehicle_step(state, dt, a_long, steering_angle, wheelbase):
    """Tích phân một bước dt bằng RK4 cho hệ ODE của xe."""

    def f(s):
        return vehicle_state_derivative(s, a_long, steering_angle, wheelbase)

    k1 = dt * f(state)
    k2 = dt * f(state + 0.5 * k1)
    k3 = dt * f(state + 0.5 * k2)
    k4 = dt * f(state + k3)

    next_state = state + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    # Không cho tốc độ âm và chuẩn hoá góc để mô phỏng ổn định.
    next_state[2] = max(0.0, next_state[2])
    next_state[3] = normalize_angle(next_state[3])

    return next_state


def default_control_profile(t):
    """
    Profile điều khiển mẫu theo thời gian.

    Trả về:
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


def generate_vehicle_trajectory(
    total_time=28.0,
    dt=0.05,
    x0=0.0,
    y0=0.0,
    v0=6.0,
    theta0=0.0,
    wheelbase=2.7,
    control_profile=None,
):
    """
    Sinh quỹ đạo xe thật (ground truth) bằng mô hình động học + RK4.

    Trả về dict gồm:
        t, x_true, y_true, v_true, theta_true, vx_true, vy_true,
        omega_true, a_long_true, steering_true
    """
    if control_profile is None:
        control_profile = default_control_profile

    num_steps = int(np.floor(total_time / dt)) + 1
    t = np.linspace(0.0, total_time, num_steps)

    state = np.array([x0, y0, v0, theta0], dtype=float)

    x_true = np.zeros(num_steps)
    y_true = np.zeros(num_steps)
    v_true = np.zeros(num_steps)
    theta_true = np.zeros(num_steps)
    vx_true = np.zeros(num_steps)
    vy_true = np.zeros(num_steps)
    omega_true = np.zeros(num_steps)
    a_long_true = np.zeros(num_steps)
    steering_true = np.zeros(num_steps)

    for i, ti in enumerate(t):
        a_long, steering = control_profile(ti)

        x_true[i] = state[0]
        y_true[i] = state[1]
        v_true[i] = state[2]
        theta_true[i] = state[3]
        vx_true[i] = state[2] * np.cos(state[3])
        vy_true[i] = state[2] * np.sin(state[3])
        omega_true[i] = yaw_rate_from_steering(state[2], steering, wheelbase)
        a_long_true[i] = a_long
        steering_true[i] = steering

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
    }


def simulate_vehicle_sensors(
    trajectory,
    gyro_std=0.02,
    speed_std=0.25,
    gps_std=1.5,
    tunnel_start_s=10.0,
    tunnel_end_s=18.0,
    seed=42,
):
    """
    Tạo dữ liệu cảm biến từ quỹ đạo thật.

    - Gyroscope: đo yaw-rate omega_z
    - Speedometer: đo tốc độ dọc v
    - GPS: đo vị trí (x, y) nhưng bị mất trong đoạn tunnel
    """
    t = trajectory["t"]
    n = len(t)

    rng = np.random.default_rng(seed)

    gyro_wz = trajectory["omega_true"] + rng.normal(0.0, gyro_std, size=n)
    speedometer_v = trajectory["v_true"] + rng.normal(0.0, speed_std, size=n)
    speedometer_v = np.maximum(speedometer_v, 0.0)

    gps_x = trajectory["x_true"] + rng.normal(0.0, gps_std, size=n)
    gps_y = trajectory["y_true"] + rng.normal(0.0, gps_std, size=n)

    gps_available = (t < tunnel_start_s) | (t > tunnel_end_s)
    gps_x[~gps_available] = np.nan
    gps_y[~gps_available] = np.nan

    return {
        "gyro_wz": gyro_wz,
        "speedometer_v": speedometer_v,
        "gps_x": gps_x,
        "gps_y": gps_y,
        "gps_available": gps_available,
        "gyro_std": gyro_std,
        "speed_std": speed_std,
        "gps_std": gps_std,
        "tunnel_start_s": tunnel_start_s,
        "tunnel_end_s": tunnel_end_s,
    }


if __name__ == "__main__":
    traj = generate_vehicle_trajectory()
    sensors = simulate_vehicle_sensors(traj)

    print(f"So mau: {len(traj['t'])}")
    print(f"Thoi gian tong: {traj['t'][-1]:.2f} s")
    print(f"Van toc cuoi: {traj['v_true'][-1]:.2f} m/s")
    print(f"Ty le GPS mat song: {(~sensors['gps_available']).mean() * 100:.1f}%")
