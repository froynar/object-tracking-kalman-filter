import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
import data_generate as dg
import kalman_filter as kf

def main():
    # --- 1. Tạo dữ liệu gốc (Ground Truth) ---
    v0 = 20.0
    angle_deg = 45.0
    dt_sim = 0.0001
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
        
        # Cập nhật (Update) với dữ liệu từ 2 cảm biến
        z = np.array([measured_x_A[i], measured_y_A[i], measured_x_B[i], measured_y_B[i]])
        x_est, P = kf.ukf_update(x_est, P, W_m, W_c, lambda_, z, R, L)
        
        # Lưu kết quả
        ukf_x.append(x_est[0])
        ukf_y.append(x_est[1])

    # --- 4. Vẽ đồ thị so sánh (Visualization) ---
    
    # Figure 1: Đường thực tế và các điểm đo đạc Radar
    plt.figure(figsize=(10, 6))
    plt.plot(true_x, true_y, label='True Trajectory', color='green', linewidth=3)
    plt.scatter(measured_x_A, measured_y_A, label='Radar A Noisy Data', color='red', marker='x', alpha=0.3)
    plt.scatter(measured_x_B, measured_y_B, label='Radar B Noisy Data', color='blue', marker='+', alpha=0.3)
    plt.title('Figure 1: Ground Truth vs Radar Measurements')
    plt.xlabel('Distance X (m)')
    plt.ylabel('Height Y (m)')
    plt.axhline(0, color='black', linewidth=1) 
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Figure 2: Đường thực tế và đường UKF dự đoán (Downsampling + Cubic Spline)
    filtered_x = np.array(ukf_x)
    filtered_y = np.array(ukf_y)

    # --- Downsampling: lấy 1 điểm mỗi 200 điểm ---
    step = 200
    idx = np.arange(0, len(filtered_x), step)
    # Luôn bao gồm điểm cuối cùng
    if idx[-1] != len(filtered_x) - 1:
        idx = np.append(idx, len(filtered_x) - 1)
    ds_x = filtered_x[idx]
    ds_y = filtered_y[idx]

    # --- Cubic Spline qua các điểm đại diện ---
    # Dùng chỉ số làm tham số t để đảm bảo đơn điệu
    t_ds = np.arange(len(ds_x))
    t_fine = np.linspace(0, t_ds[-1], 500)

    spline_x = make_interp_spline(t_ds, ds_x, k=3)(t_fine)
    spline_y = make_interp_spline(t_ds, ds_y, k=3)(t_fine)

    # --- Vẽ Figure 2 ---
    plt.figure(figsize=(10, 6))
    plt.plot(true_x, true_y, label='True Trajectory', color='green', linewidth=2, linestyle='--')
    plt.plot(filtered_x, filtered_y, color='orange', linewidth=0.5, alpha=0.05, label='UKF Raw (noisy)')
    plt.plot(spline_x, spline_y, label='UKF Smoothed (Cubic Spline)', color='darkorange', linewidth=3)
    plt.title('Figure 2: Ground Truth vs UKF Estimated Trajectory (Smoothed)')
    plt.xlabel('Distance X (m)')
    plt.ylabel('Height Y (m)')
    plt.axhline(0, color='black', linewidth=1)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    plt.show()

if __name__ == "__main__":
    main()