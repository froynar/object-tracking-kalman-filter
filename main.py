import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import UnivariateSpline
import data_generate as dg
import unscented_kalman_filter as kf


def compute_position_rmse(x_est, y_est, x_true, y_true, mask=None):
    if mask is None:
        mask = np.ones(len(x_est), dtype=bool)
    dx = x_est[mask] - x_true[mask]
    dy = y_est[mask] - y_true[mask]
    return np.sqrt(np.mean(dx**2 + dy**2))


def simulate_occlusion_by_time(z_x, z_y, t, start_s, end_s):
    z_x_occluded = np.copy(z_x)
    z_y_occluded = np.copy(z_y)
    mask = (t >= start_s) & (t <= end_s)
    z_x_occluded[mask] = np.nan
    z_y_occluded[mask] = np.nan
    return z_x_occluded, z_y_occluded


def main():
    # --- 1. Tạo dữ liệu gốc (Ground Truth) ---
    v0 = 20.0
    angle_deg = 45.0
    dt_sim = 0.01
    t, true_x, true_y = dg.generate_true_trajectory(
        v0=v0, angle_deg=angle_deg, dt=dt_sim,
        m=1.0, C_d=0.47, rho=1.225, A=0.01,
        w_x=5.0, w_y=1.0, omega_z=5.0, C_M=0.1  # Gió và lực đẩy ngang được thêm vào để làm UKF sửa sai
    )
    
    # --- 2. Thêm nhiễu ngẫu nhiên từ 2 Radar ---
    noise_A, noise_B, L = 2.05, 2.0, 50.0
    (measured_x_A, measured_y_A), (measured_x_B, measured_y_B) = dg.add_measurement_noise(
        true_x, true_y, noise_std_a=noise_A, noise_std_b=noise_B, L=L
    )

    # Giả lập che khuất (Occlusion) theo thời gian để không phụ thuộc dt_sim
    occ_a_start_s, occ_a_end_s = 1.5, 2.5
    occ_b_start_s, occ_b_end_s = 2.0, 2.7
    measured_x_A, measured_y_A = simulate_occlusion_by_time(
        measured_x_A, measured_y_A, t, occ_a_start_s, occ_a_end_s
    )
    measured_x_B, measured_y_B = simulate_occlusion_by_time(
        measured_x_B, measured_y_B, t, occ_b_start_s, occ_b_end_s
    )

    # --- 3. Áp dụng Unscented Kalman Filter (UKF) ---
    # Ước lượng vận tốc ban đầu
    angle_rad = np.radians(angle_deg)
    vx0 = v0 * np.cos(angle_rad)
    vy0 = v0 * np.sin(angle_rad)
    
    # Khởi tạo bộ lọc với toạ độ thực đầu tiên
    x_est, P, W_m, W_c, lambda_ = kf.ukf_init(true_x[0], true_y[0], vx0, vy0)
    
    # Ma trận nhiễu hệ thống (Q) và nhiễu đo lường (R)
    Q = np.diag([0.001, 0.001, 0.01, 0.01])
    R = np.diag([noise_A**2, noise_A**2, noise_B**2, noise_B**2])
    
    ukf_x, ukf_y = [], []
    
    # Chạy vòng lặp thời gian bộ lọc UKF
    for i in range(len(t)):
        # Dự báo (Prediction)
        dt_step = dt_sim if i == 0 else (t[i] - t[i-1])
        x_est, P = kf.ukf_predict(x_est, P, W_m, W_c, lambda_, dt_step, Q, m=1.0, C_d=0.47, rho=1.225, A=0.01)
        
        # Cập nhật (Update) với dữ liệu từ 2 cảm biến nếu KHÔNG bị che khuất
        # (Chỉ cập nhật khi CẢ 2 radar đều có dữ liệu hợp lệ vì hàm ukf_update đang nhận vector z 4 chiều)
        if not np.isnan(measured_x_A[i]) and not np.isnan(measured_x_B[i]):
            z = np.array([measured_x_A[i], measured_y_A[i], measured_x_B[i], measured_y_B[i]])
            x_est, P = kf.ukf_update(x_est, P, W_m, W_c, lambda_, z, R, L)
        
        # Lưu kết quả
        ukf_x.append(x_est[0])
        ukf_y.append(x_est[1])

    # --- 4. Báo cáo sai số (RMSE) ---
    ukf_x = np.array(ukf_x)
    ukf_y = np.array(ukf_y)
    occ_mask = np.isnan(measured_x_A) | np.isnan(measured_x_B)

    rmse_all     = compute_position_rmse(ukf_x, ukf_y, true_x, true_y)
    rmse_occ     = compute_position_rmse(ukf_x, ukf_y, true_x, true_y, mask=occ_mask)
    rmse_no_occ  = compute_position_rmse(ukf_x, ukf_y, true_x, true_y, mask=~occ_mask)

    print(f"RMSE vi tri toan bo:               {rmse_all:.3f} m")
    print(f"RMSE vi tri trong vung mat sensor: {rmse_occ:.3f} m")
    print(f"RMSE vi tri ngoai vung mat sensor: {rmse_no_occ:.3f} m")

    # --- 5. Vẽ đồ thị so sánh (Visualization) ---
    
    # Figure 1: Đường thực tế và các điểm đo đạc Radar
    plt.figure(figsize=(10, 6))
    plt.plot(true_x, true_y, label='True Trajectory', color='green', linewidth=3)
    plt.scatter(measured_x_A, measured_y_A, label='Radar A Noisy Data', color='red', marker='x', alpha=0.3)
    plt.scatter(measured_x_B, measured_y_B, label='Radar B Noisy Data', color='blue', marker='+', alpha=0.3)
    occ_a_mask = (t >= occ_a_start_s) & (t <= occ_a_end_s)
    if np.any(occ_a_mask):
        plt.axvspan(
            true_x[occ_a_mask][0],
            true_x[occ_a_mask][-1],
            color='red',
            alpha=0.12,
            label='Radar A occlusion'
        )

    occ_b_mask = (t >= occ_b_start_s) & (t <= occ_b_end_s)
    if np.any(occ_b_mask):
        plt.axvspan(
            true_x[occ_b_mask][0],
            true_x[occ_b_mask][-1],
            color='orange',
            alpha=0.16,
            label='Radar B occlusion'
        )
    plt.title('Figure 1: Ground Truth vs Radar Measurements')
    plt.xlabel('Distance X (m)')
    plt.ylabel('Height Y (m)')
    plt.axhline(0, color='black', linewidth=1) 
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Figure 2: Đường thực tế và đường UKF dự đoán (UnivariateSpline smoothing)
    filtered_x = ukf_x
    filtered_y = ukf_y

    # --- Tham số hoá bằng chỉ số để đảm bảo đơn điệu ---
    n = len(filtered_x)
    t_param = np.arange(n, dtype=float)

    # --- UnivariateSpline với s cực lớn → ép mượt tuyệt đối ---
    s_value = n * 50.0
    spline_x = UnivariateSpline(t_param, filtered_x, k=3, s=s_value)
    spline_y = UnivariateSpline(t_param, filtered_y, k=3, s=s_value)

    t_fine = np.linspace(0, n - 1, 1000)
    smooth_x = spline_x(t_fine)
    smooth_y = spline_y(t_fine)

    # --- Vẽ Figure 2 ---
    plt.figure(figsize=(10, 6))
    plt.plot(true_x, true_y, label='True Trajectory', color='green', linewidth=2, linestyle='--')
    plt.plot(smooth_x, smooth_y, label='UKF Smoothed (UnivariateSpline)', color='darkorange', linewidth=3)
    plt.title('Figure 2: Ground Truth vs UKF Estimated Trajectory (Smoothed)')
    plt.xlabel('Distance X (m)')
    plt.ylabel('Height Y (m)')
    plt.axhline(0, color='black', linewidth=1)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    plt.show()

if __name__ == "__main__":
    main()
