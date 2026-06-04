import numpy as np

N_STATE = 4


def ukf_init(x0, y0, vx0, vy0, theta0=None):
    """
    Khởi tạo Unscented Kalman Filter.

    Tham số:
        x0, y0   : Vị trí ban đầu (m)
        vx0, vy0 : Vận tốc ban đầu (m/s)
        theta0   : Góc hướng ban đầu (rad), tuỳ chọn cho bài toán 5-state

    Trả về:
        x       : Vector trạng thái [x, y, vx, vy] hoặc [x, y, vx, vy, theta]^T
        P       : Ma trận hiệp phương sai ban đầu
        W_m     : Trọng số tính giá trị trung bình (Mean)
        W_c     : Trọng số tính hiệp phương sai (Covariance)
        lambda_ : Hệ số tỷ lệ dùng cho Sigma Points
    """
    if theta0 is None:
        x = np.array([x0, y0, vx0, vy0], dtype=float)
    else:
        x = np.array([x0, y0, vx0, vy0, theta0], dtype=float)

    n = len(x)

    # 1. Ma trận hiệp phương sai ban đầu
    P = np.eye(n) * 1.0  # Giả định sai số ban đầu đều = 1

    # 2. Siêu tham số Unscented Transform (UT)
    #    alpha : Độ phân tán của Sigma Points quanh trung bình (càng nhỏ càng sát)
    #    kappa : Tham số phụ (thường = 0)
    #    beta  : Mã hoá tri thức về phân phối (beta = 2 tối ưu cho Gauss)
    alpha = 1e-3
    kappa = 0
    beta  = 2

    # 3. Hệ số tỷ lệ lambda
    #    lambda = alpha^2 * (n + kappa) - n
    lambda_ = alpha**2 * (n + kappa) - n

    # 4. Tính trọng số W_m (cho Mean) và W_c (cho Covariance)
    #    Tổng cộng có 2n + 1 = 9 điểm Sigma
    num_sigma = 2 * n + 1
    W_m = np.full(num_sigma, 1.0 / (2.0 * (n + lambda_)))
    W_c = np.full(num_sigma, 1.0 / (2.0 * (n + lambda_)))

    #    Điểm trung tâm (index 0) có trọng số riêng:
    #    W_m[0] = lambda / (n + lambda)
    #    W_c[0] = lambda / (n + lambda) + (1 - alpha^2 + beta)
    W_m[0] = lambda_ / (n + lambda_)
    W_c[0] = lambda_ / (n + lambda_) + (1.0 - alpha**2 + beta)

    return x, P, W_m, W_c, lambda_


# ============================================================================
# HÀM PHỤ: TẠO SIGMA POINTS
# ============================================================================
def _sigma_points(x, P, lambda_):
    """
    Tạo 2n+1 điểm Sigma từ phân phối (x, P).

    Toán học:
        Tính ma trận căn bậc hai: L = cholesky( (n + lambda) * P )
        Điểm trung tâm : S_0     = x
        Điểm vệ tinh   : S_i     = x + L[:,i-1]       (i = 1..n)
                          S_{n+i} = x - L[:,i-1]       (i = 1..n)

    Trả về:
        sigmas : Mảng (2n+1, n), mỗi hàng là một điểm Sigma
    """
    n = len(x)
    num_sigma = 2 * n + 1
    sigmas = np.zeros((num_sigma, n))

    # Phân rã Cholesky: L @ L^T = (n + lambda) * P
    # L là ma trận tam giác dưới
    L = np.linalg.cholesky((n + lambda_) * P)

    # Điểm trung tâm
    sigmas[0] = x

    # Các cặp điểm vệ tinh đối xứng
    for i in range(n):
        sigmas[i + 1]     = x + L[:, i]
        sigmas[n + i + 1] = x - L[:, i]

    return sigmas


# ============================================================================
# HÀM PHỤ: RK4 CHO MỘT BƯỚC DỰ BÁO TRẠNG THÁI
# ============================================================================
def _rk4_predict_step(state, dt, m, C_d, rho, A, g):
    """
    Giải ODE chuyển động trong khoảng dt bằng Runge-Kutta 4.

    Mô hình dự báo CHỈ biết Trọng lực + Lực cản không khí.
    (Không biết về Gió và Magnus → đây là nguồn sai số mà UKF phải tự sửa.)

    Trạng thái: s = [x, y, vx, vy]
    Đạo hàm  : ds/dt = [vx, vy, ax, ay]

    Tham số:
        state       : Trạng thái hiện tại [x, y, vx, vy]
        dt          : Bước thời gian (s)
        m, C_d, rho, A, g : Các hằng số vật lý
    """
    def deriv(s):
        # Tách trạng thái
        vx_s, vy_s = s[2], s[3] # ko cần xét x y 

        # Tốc độ toàn phần: |v| = sqrt(vx^2 + vy^2)
        v_mag = np.sqrt(vx_s**2 + vy_s**2)

        # Hệ số cản: k = 0.5 * rho * C_d * A / m
        k_drag = 0.5 * rho * C_d * A / m

        # Gia tốc theo X (chỉ có lực cản)
        ax = -k_drag * v_mag * vx_s

        # Gia tốc theo Y (trọng lực + lực cản)
        ay = -g - k_drag * v_mag * vy_s

        return np.array([vx_s, vy_s, ax, ay])

    # Bốn bước RK4 chuẩn:
    #   k1 = dt * f(s_n)
    #   k2 = dt * f(s_n + k1/2)
    #   k3 = dt * f(s_n + k2/2)
    #   k4 = dt * f(s_n + k3)
    #   s_{n+1} = s_n + (k1 + 2*k2 + 2*k3 + k4) / 6
    k1 = dt * deriv(state)
    k2 = dt * deriv(state + 0.5 * k1)
    k3 = dt * deriv(state + 0.5 * k2)
    k4 = dt * deriv(state + k3)

    return state + (k1 + 2.0*k2 + 2.0*k3 + k4) / 6.0


# ============================================================================
# HÀM PHỤ: RK4 CHO MÔ HÌNH XE 5-STATE
# ============================================================================
def _normalize_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def rk4_car_step(state, dt, wz):
    """
    Tích phân RK4 cho mô hình xe 5-state: [x, y, vx, vy, theta].

    Input:  wz = yaw-rate từ gyro (rad/s), coi như hằng số trong khoảng dt.
    ODE:
        dx/dt     = vx
        dy/dt     = vy
        dvx/dt    = -vy * wz
        dvy/dt    =  vx * wz
        dtheta/dt = wz
    """
    def deriv(s):
        _, _, vx_, vy_, _ = s
        return np.array([vx_, vy_, -vy_ * wz, vx_ * wz, wz], dtype=float)

    k1 = dt * deriv(state)
    k2 = dt * deriv(state + 0.5 * k1)
    k3 = dt * deriv(state + 0.5 * k2)
    k4 = dt * deriv(state + k3)

    next_state = state + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    next_state[4] = _normalize_angle(next_state[4])
    return next_state


# ============================================================================
# HÀM DỰ BÁO (PREDICT)
# ============================================================================
def ukf_predict(
    x,
    P,
    W_m,
    W_c,
    lambda_,
    dt,
    Q,
    m=1.0,
    C_d=0.47,
    rho=1.225,
    A=0.01,
    g=9.81,
    f_func=None,
):
    """
    Bước Predict: Dự đoán trạng thái tương lai.

    Quy trình:
        1. Tạo Sigma Points từ (x, P)
        2. Truyền mỗi điểm Sigma qua hàm chuyển trạng thái f
        3. Tổng hợp lại thành x_prior và P_prior

    Tham số:
        x, P          : Trạng thái và hiệp phương sai hiện tại
        W_m, W_c      : Trọng số (từ ukf_init)
        lambda_       : Hệ số tỷ lệ (từ ukf_init)
        dt            : Bước thời gian (s)
        Q             : Ma trận nhiễu quá trình (Process Noise), kích thước n×n
        m, C_d, rho, A, g : Hằng số vật lý cho mô hình mặc định
        f_func        : Hàm chuyển trạng thái tuỳ chỉnh, dạng f(state, dt) -> state_moi
                None -> dùng mô hình đạn đạo RK4 mặc định

    Trả về:
        x_prior, P_prior : Trạng thái và hiệp phương sai dự đoán
    """
    n = len(x)

    # ---- Bước 1: Tạo Sigma Points ----
    sigmas = _sigma_points(x, P, lambda_)

    # ---- Bước 2: Lan truyền từng Sigma Point qua mô hình chuyển trạng thái ----
    sigmas_f = np.zeros_like(sigmas)
    for i in range(2 * n + 1):
        if f_func is not None:
            sigmas_f[i] = np.asarray(f_func(sigmas[i], dt), dtype=float)
        else:
            sigmas_f[i] = _rk4_predict_step(sigmas[i], dt, m, C_d, rho, A, g)

    # ---- Bước 3a: Tính trạng thái trung bình dự đoán ----
    # x_prior = Σ W_m[i] * sigmas_f[i]
    x_prior = W_m @ sigmas_f

    # ---- Bước 3b: Tính hiệp phương sai dự đoán ----
    # P_prior = Σ W_c[i] * (sigmas_f[i] - x_prior) @ (sigmas_f[i] - x_prior)^T  +  Q
    diff = sigmas_f - x_prior
    P_prior = (W_c[:, None] * diff).T @ diff + Q

    return x_prior, P_prior


# ============================================================================
# HÀM ĐO LƯỜNG (Measurement function h)
# ============================================================================
def _measurement_function(sigma_state):
    """
    Hàm h: Chuyển đổi trạng thái → không gian đo lường.

    Cả Radar A (tại 0,0) và Radar B (tại L,0) đều đo trực tiếp toạ độ (x, y)
    của vật thể trong hệ toạ độ tuyệt đối, nhưng mỗi cái có nhiễu riêng.

    Đầu vào : state = [x, y, vx, vy]
    Đầu ra  : z     = [x_A, y_A, x_B, y_B]
                     = [x,   y,   x,   y  ]
    """
    x_s, y_s = sigma_state[0], sigma_state[1]
    return np.array([x_s, y_s, x_s, y_s])


# ============================================================================
# HÀM CẬP NHẬT (UPDATE)
# ============================================================================
def ukf_update(x_prior, P_prior, W_m, W_c, lambda_, z, R, L=None, h_func=None):
    """
    Bước Update: Sửa lại dự đoán dựa trên phép đo thực tế.

    Quy trình:
        1. Tạo lại Sigma Points từ phân phối prior
        2. Chuyển Sigma Points sang không gian đo lường (hàm h)
        3. Tính z_pred (dự đoán đo lường) và S (hiệp phương sai đo lường)
        4. Tính Pxz (Cross-covariance giữa trạng thái và đo lường)
        5. Tính Kalman Gain K = Pxz @ S^{-1}
        6. Cập nhật x_posterior và P_posterior

    Tham số:
        x_prior, P_prior : Trạng thái và hiệp phương sai dự đoán (từ predict)
        W_m, W_c, lambda_ : Trọng số và hệ số (từ ukf_init)
        z                : Vector đo lường thực tế (kích thước bất kỳ)
        R                : Ma trận nhiễu đo lường (Measurement Noise), kích thước n_z×n_z
        L                : Tham số cũ giữ để tương thích (không dùng trong hàm này)
        h_func           : Hàm đo lường tuỳ chỉnh, dạng h(state) -> z
                   None -> dùng hàm radar mặc định [x_A, y_A, x_B, y_B]

    Trả về:
        x_posterior, P_posterior : Trạng thái và hiệp phương sai sau cập nhật
    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    R = np.atleast_2d(np.asarray(R, dtype=float))

    n   = len(x_prior)
    n_z = len(z)

    # ---- Bước 1: Tạo Sigma Points từ prior ----
    sigmas = _sigma_points(x_prior, P_prior, lambda_)

    # ---- Bước 2: Chuyển sang không gian đo lường ----
    sigmas_h = np.zeros((2 * n + 1, n_z))
    for i in range(2 * n + 1):
        if h_func is not None:
            sigmas_h[i] = np.asarray(h_func(sigmas[i]), dtype=float)
        else:
            sigmas_h[i] = _measurement_function(sigmas[i])

    # ---- Bước 3a: Dự đoán đo lường trung bình ----
    # z_pred = Σ W_m[i] * sigmas_h[i]
    z_pred = W_m @ sigmas_h

    # ---- Bước 3b: Ma trận hiệp phương sai đo lường S ----
    # S = Σ W_c[i] * (sigmas_h[i] - z_pred) @ (sigmas_h[i] - z_pred)^T  +  R
    diff_z = sigmas_h - z_pred
    S = (W_c[:, None] * diff_z).T @ diff_z + R

    # ---- Bước 4: Cross-covariance Pxz ----
    # Pxz = Σ W_c[i] * (sigmas[i] - x_prior) @ (sigmas_h[i] - z_pred)^T
    diff_x = sigmas - x_prior
    Pxz = (W_c[:, None] * diff_x).T @ diff_z

    # ---- Bước 5: Kalman Gain ----
    # K = Pxz @ S^{-1}
    K = Pxz @ np.linalg.inv(S)

    # ---- Bước 6: Cập nhật Posterior ----
    # x_posterior = x_prior + K @ (z - z_pred)        ← "innovation"
    # P_posterior = P_prior - K @ S @ K^T
    innovation  = z - z_pred
    x_posterior = x_prior + K @ innovation
    P_posterior = P_prior - K @ S @ K.T

    return x_posterior, P_posterior
