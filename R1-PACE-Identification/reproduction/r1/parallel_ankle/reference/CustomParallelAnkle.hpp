#ifndef CUSTOM_PARALLEL_ANKLE_HPP
#define CUSTOM_PARALLEL_ANKLE_HPP

#include <Eigen/Dense>
#include <array>

// =========================================================
// 电机空间 (Motor Space - p)
// 包含 4 个元素，索引对应如下：
// [0]: 左踝上电机 (Left Upper)  - 向上为负，向下为正
// [1]: 左踝下电机 (Left Lower)  - 向上为正，向下为负
//[2]: 右踝上电机 (Right Upper) - 向上为正，向下为负
// [3]: 右踝下电机 (Right Lower) - 向上为负，向下为正
// =========================================================
struct MotorSpace {
    std::array<double, 4> q_a_p;    // 电机角度 (rad)
    std::array<double, 4> qdot_a_p; // 电机角速度 (rad/s)
    std::array<double, 4> tor_a_p;  // 电机输出力矩 (Nm)
};

// =========================================================
// 关节空间 (Joint Space - s)
// 包含 4 个元素，索引对应如下：
// [0]: 左踝 Pitch - 脚尖向下为正
// [1]: 左踝 Roll  - 向左为正
// [2]: 右踝 Pitch - 脚尖向下为正
// [3]: 右踝 Roll  - 向左为正
// =========================================================
struct JointSpace {
    std::array<double, 4> q_a_s;    // 关节角度 (rad)
    std::array<double, 4> qdot_a_s; // 关节角速度 (rad/s)
    std::array<double, 4> tor_a_s;  // 关节期望力矩 (Nm)
};

class CustomParallelAnkle {
public:
    CustomParallelAnkle();
    
    // 逆向转换：输入 关节状态(s)，返回 电机状态(p)
    MotorSpace s_to_p(const JointSpace& s_in) const;

    // 正向转换：输入 电机状态(p)，返回 关节状态(s)
    JointSpace p_to_s(const MotorSpace& p_in) const;

private:
    // --- 真实机械参数 ---
    Eigen::Vector3d L_ra1, L_rb1_0, L_rc1_0; // 左腿上电机(Motor 1)
    Eigen::Vector3d L_ra2, L_rb2_0, L_rc2_0; // 左腿下电机(Motor 2)
    double L_rod1_len, L_rod2_len;

    Eigen::Vector3d R_ra1, R_rb1_0, R_rc1_0; // 右腿上电机(Motor 1)
    Eigen::Vector3d R_ra2, R_rb2_0, R_rc2_0; // 右腿下电机(Motor 2)
    double R_rod1_len, R_rod2_len;

    // --- 内部数学函数 ---
    Eigen::Matrix3d _Ry(double theta) const;
    Eigen::Matrix3d _Rx(double theta) const;
    Eigen::Matrix3d _foot_rot(double pitch, double roll) const;

    double _solve_leg_ik(double pitch, double roll, const Eigen::Vector3d& ra, const Eigen::Vector3d& rb_0, const Eigen::Vector3d& rc_0, double rod_len) const;
    Eigen::Matrix2d _calc_leg_jac(double pitch, double roll, double th1, double th2,
                                  const Eigen::Vector3d& ra1, const Eigen::Vector3d& rb1_0, const Eigen::Vector3d& rc1_0,
                                  const Eigen::Vector3d& ra2, const Eigen::Vector3d& rb2_0, const Eigen::Vector3d& rc2_0) const;
    void _solve_leg_fk(double th1, double th2,
                       const Eigen::Vector3d& ra1, const Eigen::Vector3d& rb1_0, const Eigen::Vector3d& rc1_0, double rod1_len,
                       const Eigen::Vector3d& ra2, const Eigen::Vector3d& rb2_0, const Eigen::Vector3d& rc2_0, double rod2_len,
                       double& pitch, double& roll) const;
};

#endif // CUSTOM_PARALLEL_ANKLE_HPP