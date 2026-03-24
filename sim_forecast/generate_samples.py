"""生成 5 个符合 sim_forecast 格式的样例数据文件"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).parent / "sample_data"
OUT.mkdir(exist_ok=True)
np.random.seed(42)


def ts(T, base, amp, freq, trend=0.0, noise_std=0.02):
    """生成带趋势+周期+噪声的时序"""
    t = np.arange(T, dtype=float)
    noise_scale = abs(base) if base != 0 else 1.0
    return (base
            + amp * np.sin(2 * np.pi * freq * t / T)
            + trend * t / T
            + np.random.normal(0, noise_std * noise_scale, T))


# ─────────────────────────────────────────────────────────────────────
# 样例1: CFD 多监测点仿真（6 监测点 × 400 时间步）
#   实体列:           probe_id
#   时间列:           time_s
#   目标变量:         pressure_pa, temperature_k, velocity_mag_ms
#   动态数值协变量:   inlet_vel_ms, wall_heat_flux_wm2
#   动态类别协变量:   flow_regime (0=层流, 1=过渡, 2=湍流)
#   静态数值协变量:   probe_x_m, probe_y_m
#   静态类别协变量:   zone_type (0=进口区, 1=主流区, 2=出口区)
# ─────────────────────────────────────────────────────────────────────
print("生成 sample_01_cfd_multipoint.csv ...")

T, n_ent = 400, 6
probe_x   = np.array([0.00, 0.25, 0.50, 0.75, 1.00, 1.25])
probe_y   = np.array([0.00, 0.05, 0.10, 0.05, 0.02, 0.00])
zone_type = np.array([0,    1,    1,    1,    2,    2   ])

rows = []
for ei in range(n_ent):
    pid = f"P{ei:02d}"
    inlet_vel   = np.clip(ts(T, 2.0, 0.4, 3, 0.3, 0.05), 1.0, 4.0)
    wall_hf     = ts(T, 1000.0, 200.0, 1, 50.0, 0.01)
    flow_regime = (inlet_vel > 3.0).astype(int) + (inlet_vel > 3.5).astype(int)
    pressure    = ts(T, 500 + 300 * probe_x[ei], 50 * (1 + probe_x[ei]), 4, -20.0, 0.005)
    temperature = ts(T, 300 + 10 * probe_y[ei] + wall_hf.mean() * 0.01, 15.0, 2, 5.0, 0.002)
    vel_mag     = ts(T, inlet_vel.mean() * (1 + 0.3 * probe_x[ei]), 0.2, 5, 0.1, 0.02)

    for i in range(T):
        rows.append({
            "probe_id":           pid,
            "time_s":             round(i * 0.01, 4),
            "pressure_pa":        round(float(pressure[i]), 3),
            "temperature_k":      round(float(temperature[i]), 3),
            "velocity_mag_ms":    round(float(vel_mag[i]), 4),
            "inlet_vel_ms":       round(float(inlet_vel[i]), 4),
            "wall_heat_flux_wm2": round(float(wall_hf[i]), 2),
            "flow_regime":        int(flow_regime[i]),
            "probe_x_m":          float(probe_x[ei]),
            "probe_y_m":          float(probe_y[ei]),
            "zone_type":          int(zone_type[ei]),
        })

pd.DataFrame(rows).to_csv(OUT / "sample_01_cfd_multipoint.csv", index=False, encoding="utf-8-sig")
print(f"  -> {len(rows)} 行 x 11 列  ({n_ent} 实体 x {T} 步)")


# ─────────────────────────────────────────────────────────────────────
# 样例2: 多体动力学仿真（5 关节 × 500 时间步）
#   实体列:           joint_id
#   目标变量:         angle_deg, angular_vel_rads, torque_nm
#   动态数值协变量:   external_load_nm, motor_current_a
#   动态类别协变量:   motion_mode (0=静止, 1=匀速, 2=加速)
#   静态数值协变量:   link_length_m, link_mass_kg
#   静态类别协变量:   joint_type (0=转动, 1=移动)
# ─────────────────────────────────────────────────────────────────────
print("生成 sample_02_multibody_dynamics.csv ...")

T, n_ent = 500, 5
link_len   = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
link_mass  = np.array([2.50, 1.80, 1.20, 0.80, 0.40])
joint_type = np.array([0,    0,    0,    1,    0   ])

rows = []
for ei in range(n_ent):
    # 运动模式（分段切换）
    mode = np.zeros(T, dtype=int)
    mode[50:200]  = 1
    mode[200:350] = 2
    mode[350:450] = 1

    ext_load   = ts(T, 5.0 * link_mass[ei], 2.0, 3, 1.0, 0.05)
    motor_curr = ts(T, 3.0, 0.8, 5, 0.2, 0.03)

    # 关节角度（梯形运动数值积分）
    angle = np.zeros(T)
    ang_v = 0.0
    for i in range(1, T):
        target_v = {0: 0.0, 1: 15.0, 2: 30.0}[mode[i]]
        ang_v   += 0.05 * (target_v - ang_v) + np.random.normal(0, 0.2)
        angle[i] = angle[i - 1] + ang_v * 0.01
    angle   = np.clip(angle, -90.0, 90.0)
    ang_vel = np.gradient(angle) / 0.01

    ang_acc = np.gradient(ang_vel) / 0.01
    torque  = (link_mass[ei] * link_len[ei] ** 2 * ang_acc
               + ext_load + np.random.normal(0, 0.5, T))

    for i in range(T):
        rows.append({
            "joint_id":          f"J{ei}",
            "angle_deg":         round(float(angle[i]), 4),
            "angular_vel_rads":  round(float(ang_vel[i] * np.pi / 180), 6),
            "torque_nm":         round(float(torque[i]), 4),
            "external_load_nm":  round(float(ext_load[i]), 4),
            "motor_current_a":   round(float(motor_curr[i]), 4),
            "motion_mode":       int(mode[i]),
            "link_length_m":     float(link_len[ei]),
            "link_mass_kg":      float(link_mass[ei]),
            "joint_type":        int(joint_type[ei]),
        })

pd.DataFrame(rows).to_csv(OUT / "sample_02_multibody_dynamics.csv", index=False, encoding="utf-8-sig")
print(f"  -> {len(rows)} 行 x 10 列  ({n_ent} 实体 x {T} 步)")


# ─────────────────────────────────────────────────────────────────────
# 样例3: 热管理仿真（4 热区 × 350 时间步） — Excel 格式
#   实体列:           zone_id
#   时间列:           time_step
#   目标变量:         temp_celsius, heat_flux_wm2, thermal_resistance_kw
#   动态数值协变量:   ambient_temp_c, power_dissip_w, coolant_flow_lpm
#   静态数值协变量:   thermal_mass_jk, surface_area_m2
#   静态类别协变量:   cooling_type (0=被动, 1=强迫风冷, 2=液冷)
# ─────────────────────────────────────────────────────────────────────
print("生成 sample_03_thermal_management.xlsx ...")

T, n_ent   = 350, 4
zone_names  = ["CPU_Core", "GPU_Die", "Memory_Bank", "Power_Supply"]
therm_mass  = np.array([150.0, 200.0, 80.0,  300.0])
surf_area   = np.array([0.004, 0.006, 0.010, 0.015])
cooling_tp  = np.array([2,     2,     1,     1    ])
base_power  = np.array([80.0,  150.0, 30.0,  120.0])
amp_power   = np.array([20.0,  40.0,  8.0,   30.0 ])
htc         = np.array([500.0, 600.0, 300.0, 400.0])  # 换热系数

rows = []
for ei in range(n_ent):
    ambient   = ts(T, 25.0, 5.0, 1, 2.0, 0.01)
    power_dis = ts(T, base_power[ei], amp_power[ei], 3, base_power[ei] * 0.1, 0.01)
    coolant   = ts(T, [3.0, 4.0, 1.5, 2.0][ei], 0.5, 2, 0.0, 0.02)

    # 温度：热平衡差分求解
    temp = np.zeros(T)
    temp[0] = ambient[0] + power_dis[0] / (surf_area[ei] * htc[ei])
    for i in range(1, T):
        q_cool = ((temp[i - 1] - ambient[i]) * surf_area[ei]
                  * htc[ei] * (1 + 0.1 * coolant[i]))
        dT     = (power_dis[i] - q_cool) / therm_mass[ei]
        temp[i] = temp[i - 1] + dT + np.random.normal(0, 0.05)

    heat_flux = power_dis / surf_area[ei]
    therm_res = (temp - ambient) / np.clip(power_dis, 1.0, None)

    for i in range(T):
        rows.append({
            "zone_id":                zone_names[ei],
            "time_step":              i,
            "temp_celsius":           round(float(temp[i]), 3),
            "heat_flux_wm2":          round(float(heat_flux[i]), 2),
            "thermal_resistance_kw":  round(float(therm_res[i]), 6),
            "ambient_temp_c":         round(float(ambient[i]), 3),
            "power_dissip_w":         round(float(power_dis[i]), 3),
            "coolant_flow_lpm":       round(float(coolant[i]), 4),
            "thermal_mass_jk":        float(therm_mass[ei]),
            "surface_area_m2":        float(surf_area[ei]),
            "cooling_type":           int(cooling_tp[ei]),
        })

pd.DataFrame(rows).to_excel(
    OUT / "sample_03_thermal_management.xlsx",
    index=False, sheet_name="thermal_sim"
)
print(f"  -> {len(rows)} 行 x 11 列  ({n_ent} 实体 x {T} 步) [Excel]")


# ─────────────────────────────────────────────────────────────────────
# 样例4: 整车动力学仿真（3 车辆配置 × 600 时间步） — 最全格式
#   实体列:           config_id
#   目标变量:         lateral_accel_g, yaw_rate_rads, body_roll_deg, slip_angle_deg
#   动态数值协变量:   speed_kmh, steering_input_deg, brake_pressure_mpa
#   动态类别协变量:   road_condition (0=干燥, 1=湿滑, 2=冰面)
#                    drive_request  (0=匀速, 1=加速, 2=制动)
#   静态数值协变量:   wheelbase_m, cg_height_m, front_weight_ratio
#   静态类别协变量:   drive_type (0=前驱FWD, 1=后驱RWD, 2=四驱AWD)
# ─────────────────────────────────────────────────────────────────────
print("生成 sample_04_vehicle_dynamics.csv ...")

T, n_ent     = 600, 3
config_ids   = ["Sedan_FWD", "SUV_AWD", "Sports_RWD"]
wheelbase    = np.array([2.70, 2.90, 2.55])
cg_height    = np.array([0.52, 0.68, 0.40])
front_wt     = np.array([0.62, 0.55, 0.48])
drive_type   = np.array([0,    2,    1   ])

rows = []
for ei in range(n_ent):
    # 车速（分段加速-匀速-制动）
    speed = np.zeros(T)
    v = 20.0
    for i in range(T):
        if   i < 100: v = min(v + 0.5, 80.0)
        elif i < 300: v = v + np.random.normal(0, 0.5)
        elif i < 400: v = max(v - 0.8, 40.0)
        elif i < 500: v = v + np.random.normal(0, 0.3)
        else:         v = max(v - 1.2, 0.0)
        speed[i] = max(v, 0.0)

    # 转向输入（双频正弦 + 噪声）
    t_arr = np.arange(T, dtype=float)
    steer = (20.0 * np.sin(2 * np.pi * t_arr / 200)
             + 5.0 * np.sin(2 * np.pi * t_arr / 80)
             + np.random.normal(0, 1.5, T))

    # 制动压力
    brake = np.zeros(T)
    brake[300:400] = ts(100, 3.0, 1.5, 3, 0.0, 0.05)
    brake[500:]    = ts(100, 5.0, 2.0, 2, 0.0, 0.05)
    brake = np.clip(brake, 0.0, None)

    # 路面条件
    road = np.zeros(T, dtype=int)
    road[200:250] = 1
    road[450:480] = 2
    road[480:500] = 1

    # 驾驶请求
    drive_req = np.zeros(T, dtype=int)
    drive_req[:100]    = 1
    drive_req[300:400] = 2
    drive_req[500:]    = 2

    # 动力学计算
    mu = np.where(road == 0, 0.9, np.where(road == 1, 0.5, 0.2))
    lat_accel = ((steer / 90.0) * speed / 100.0 * mu * 0.3
                 * (1.0 - 0.1 * cg_height[ei])
                 + np.random.normal(0, 0.01, T))
    yaw_rate  = (lat_accel * 9.81 / np.clip(speed * 1000 / 3600, 1.0, None)
                 + np.random.normal(0, 0.005, T))
    roll_ang  = (lat_accel * 9.81 * cg_height[ei] / (wheelbase[ei] * 9.81) * 57.3
                 + np.random.normal(0, 0.05, T))
    slip_ang  = (np.arctan(lat_accel * 9.81
                            / np.clip((speed * 1000 / 3600) ** 2, 1.0, None)) * 57.3
                 + np.random.normal(0, 0.02, T))

    for i in range(T):
        rows.append({
            "config_id":           config_ids[ei],
            "lateral_accel_g":     round(float(lat_accel[i]), 5),
            "yaw_rate_rads":       round(float(yaw_rate[i]), 6),
            "body_roll_deg":       round(float(roll_ang[i]), 4),
            "slip_angle_deg":      round(float(slip_ang[i]), 5),
            "speed_kmh":           round(float(speed[i]), 3),
            "steering_input_deg":  round(float(steer[i]), 3),
            "brake_pressure_mpa":  round(float(brake[i]), 4),
            "road_condition":      int(road[i]),
            "drive_request":       int(drive_req[i]),
            "wheelbase_m":         float(wheelbase[ei]),
            "cg_height_m":         float(cg_height[ei]),
            "front_weight_ratio":  float(front_wt[ei]),
            "drive_type":          int(drive_type[ei]),
        })

pd.DataFrame(rows).to_csv(OUT / "sample_04_vehicle_dynamics.csv", index=False, encoding="utf-8-sig")
print(f"  -> {len(rows)} 行 x 14 列  ({n_ent} 实体 x {T} 步)")


# ─────────────────────────────────────────────────────────────────────
# 样例5: 单实体电力电子仿真（无实体列，最简格式，300 时间步）
#   目标变量:         voltage_v, current_a, power_kw
#   动态数值协变量:   load_factor, temperature_c, frequency_hz
#   无实体列 / 无静态协变量
# ─────────────────────────────────────────────────────────────────────
print("生成 sample_05_single_entity.csv ...")

T = 300
t_arr = np.arange(T, dtype=float)

load_factor = np.clip(ts(T, 0.60, 0.25, 4, 0.10, 0.03), 0.05, 1.0)
temp_c      = ts(T, 45.0, 8.0, 2, 5.0, 0.01)
freq_hz     = ts(T, 50.0, 0.5, 6, 0.0, 0.001)
voltage     = ts(T, 220.0, 5.0, 3, -2.0, 0.002) * (1.0 - 0.05 * load_factor)
current     = (load_factor * 20.0
               + 2.0 * np.sin(2 * np.pi * 3 * t_arr / T)
               + np.random.normal(0, 0.2, T))
power       = voltage * current / 1000.0

df5 = pd.DataFrame({
    "time_step":    t_arr.astype(int),
    "voltage_v":    voltage.round(4),
    "current_a":    current.round(4),
    "power_kw":     power.round(6),
    "load_factor":  load_factor.round(4),
    "temperature_c": temp_c.round(3),
    "frequency_hz": freq_hz.round(4),
})
df5.to_csv(OUT / "sample_05_single_entity.csv", index=False, encoding="utf-8-sig")
print(f"  -> {len(df5)} 行 x 7 列  (单实体 x {T} 步)")


# ─────────────────────────────────────────────────────────────────────
# 汇总
# ─────────────────────────────────────────────────────────────────────
print("\n全部生成完成！文件清单:")
for f in sorted(OUT.iterdir()):
    size_kb = f.stat().st_size / 1024
    print(f"  {f.name:<50} {size_kb:>8.1f} KB")
