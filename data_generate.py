import numpy as np

def acceleration(vx, vy, g, m, C_d, rho, A, w_x, w_y, omega_z, C_M):
    # Tính gia tốc tổng hợp [ax, ay] từ 3 thành phần lực:
    #   1) Trọng lực
    #   2) Lực cản không khí (Drag)
    #   3) Lực Magnus (Xoáy)

    # Tham số:
    #    vx, vy   : Vận tốc hiện tại của vật (m/s)
    #     g        : Gia tốc trọng trường (m/s^2)
    #     m        : Khối lượng vật (kg)
    #     C_d      : Hệ số lực cản không khí
    #     rho      : Mật độ không khí (kg/m^3)
    #     A        : Diện tích tiết diện ngang (m^2)
    #     w_x, w_y : Vận tốc gió theo phương x, y (m/s)
    #     omega_z  : Vận tốc góc xoáy quanh trục Z (rad/s)
    #     C_M      : Hệ số Magnus

    # Lực gió
    v_rel_x = vx - w_x
    v_rel_y = vy - w_y

    v_rel_mag = np.sqrt(v_rel_x**2 + v_rel_y**2)

    # Lực cản không khí
    k_drag = 0.5 * rho * C_d * A / m
    a_drag_x = -k_drag * v_rel_mag * v_rel_x # a = -(k.v_mag^2).vx/v_mag
    a_drag_y = -k_drag * v_rel_mag * v_rel_y

    # Lực Magnus
    k_magnus = C_M / m
    a_magnus_x = -k_magnus * omega_z * v_rel_y
    a_magnus_y =  k_magnus * omega_z * v_rel_x

    # Tổng hợp
    ax = a_drag_x + a_magnus_x
    ay = -g + a_drag_y + a_magnus_y

    return ax, ay


def generate_true_trajectory(v0=20.0, angle_deg=45.0, dt=0.01, m=1.0, C_d=0.47, rho=1.225, A=0.01, w_x=0.0, w_y=0.0, omega_z=0.0, C_M=0.0):
    
    g = 9.81
    angle_rad = np.radians(angle_deg)

    vx = v0 * np.cos(angle_rad)
    vy = v0 * np.sin(angle_rad)

    x, y = 0.0, 0.0 # Có thể thay đổi
    t_current = 0.0

    t_list  = [t_current]
    x_list  = [x]
    y_list  = [y]

    # Rút gọn hàm tính gia tốc để sử dụng trong RK4
    def accel(vx_local, vy_local):
        return acceleration(vx_local, vy_local, g, m, C_d, rho, A, w_x, w_y, omega_z, C_M)

    # RK4
    while y >= 0.0 or len(t_list) < 2: # Chạy ít nhất 1 lần (y<0)
        ax1, ay1 = accel(vx, vy)
        k1_vx = dt * ax1
        k1_vy = dt * ay1
        k1_x  = dt * vx
        k1_y  = dt * vy

        ax2, ay2 = accel(vx + 0.5 * k1_vx, vy + 0.5 * k1_vy)
        k2_vx = dt * ax2
        k2_vy = dt * ay2
        k2_x  = dt * (vx + 0.5 * k1_vx)
        k2_y  = dt * (vy + 0.5 * k1_vy)

        ax3, ay3 = accel(vx + 0.5 * k2_vx, vy + 0.5 * k2_vy)
        k3_vx = dt * ax3
        k3_vy = dt * ay3
        k3_x  = dt * (vx + 0.5 * k2_vx)
        k3_y  = dt * (vy + 0.5 * k2_vy)

        ax4, ay4 = accel(vx + k3_vx, vy + k3_vy)
        k4_vx = dt * ax4
        k4_vy = dt * ay4
        k4_x  = dt * (vx + k3_vx)
        k4_y  = dt * (vy + k3_vy)

        x = x + (k1_x + 2*k2_x + 2*k3_x + k4_x) / 6.0
        y = y + (k1_y + 2*k2_y + 2*k3_y + k4_y) / 6.0

        vx = vx + (k1_vx + 2*k2_vx + 2*k3_vx + k4_vx) / 6.0
        vy = vy + (k1_vy + 2*k2_vy + 2*k3_vy + k4_vy) / 6.0

        t_current += dt

        t_list.append(t_current)
        x_list.append(x)
        y_list.append(y)

    return np.array(t_list), np.array(x_list), np.array(y_list)



def add_measurement_noise(x, y, noise_std_a=1.0, noise_std_b=2.0, L=50.0):
    # Radar A ở (0,0), Radar B ở (L,0)
    noise_x_A = np.random.normal(0, noise_std_a, size=x.shape)
    noise_y_A = np.random.normal(0, noise_std_a, size=y.shape)
    z_x_A = x + noise_x_A
    z_y_A = y + noise_y_A

    noise_x_B = np.random.normal(0, noise_std_b, size=x.shape)
    noise_y_B = np.random.normal(0, noise_std_b, size=y.shape)
    z_x_B = x + noise_x_B
    z_y_B = y + noise_y_B

    return (z_x_A, z_y_A), (z_x_B, z_y_B)



def simulate_occlusion(z_x, z_y, start_index, end_index):
    # làm mờ dữ liệu trong khoảng [start_index, end_index] (bị che khuất)
    z_x_occluded = np.copy(z_x)
    z_y_occluded = np.copy(z_y)

    z_x_occluded[start_index:end_index] = np.nan
    z_y_occluded[start_index:end_index] = np.nan

    return z_x_occluded, z_y_occluded


if __name__ == "__main__":
    t, true_x, true_y = generate_true_trajectory()
    (mxA, myA), (mxB, myB) = add_measurement_noise(true_x, true_y, noise_std_a=1.0, noise_std_b=2.0)

    print(f"Số điểm quỹ đạo : {len(t)}")
    print(f"Thời gian bay    : {t[-1]:.3f}s")
    print(f"Tầm xa           : {true_x[-1]:.2f}m")
    print(f"True  X[10]      : {true_x[10]:.2f}m")
    print(f"Radar A X[10]    : {mxA[10]:.2f}m")
    print(f"Radar B X[10]    : {mxB[10]:.2f}m")
