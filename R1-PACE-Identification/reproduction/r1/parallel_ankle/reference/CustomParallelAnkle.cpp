#include "CustomParallelAnkle.hpp"
#include <iostream>
#include <cmath>

// ================= 方向映射定义 =================
const double DIR_L_UPPER = -1.0; 
const double DIR_L_LOWER =  1.0; 
const double DIR_R_UPPER =  1.0; 
const double DIR_R_LOWER = -1.0; 

const double DIR_PITCH =  1.0; 
const double DIR_ROLL  = 1.0; 
// ===============================================

CustomParallelAnkle::CustomParallelAnkle() {
    L_ra1 << -0.003, -0.043, 0.27668;
    L_rb1_0 << -0.05764, -0.053, 0.27637;
    L_rc1_0 << -0.05464, -0.03748, 0.0;
    
    L_ra2 << 0.006, 0.043, 0.16368;
    L_rb2_0 << -0.06089, 0.053, 0.16341;
    L_rc2_0 << -0.05464, 0.03748, 0.0;

    Eigen::Vector3d mirror(1.0, -1.0, 1.0);
    R_ra1 = L_ra1.cwiseProduct(mirror);
    R_rb1_0 = L_rb1_0.cwiseProduct(mirror);
    R_rc1_0 = L_rc1_0.cwiseProduct(mirror);
    
    R_ra2 = L_ra2.cwiseProduct(mirror);
    R_rb2_0 = L_rb2_0.cwiseProduct(mirror);
    R_rc2_0 = L_rc2_0.cwiseProduct(mirror);

    L_rod1_len = (L_rb1_0 - L_rc1_0).norm();
    L_rod2_len = (L_rb2_0 - L_rc2_0).norm();
    R_rod1_len = (R_rb1_0 - R_rc1_0).norm();
    R_rod2_len = (R_rb2_0 - R_rc2_0).norm();
}

Eigen::Matrix3d CustomParallelAnkle::_Ry(double theta) const {
    Eigen::Matrix3d R;
    R << std::cos(theta), 0, std::sin(theta), 0, 1, 0, -std::sin(theta), 0, std::cos(theta);
    return R;
}

Eigen::Matrix3d CustomParallelAnkle::_Rx(double theta) const {
    Eigen::Matrix3d R;
    R << 1, 0, 0, 0, std::cos(theta), -std::sin(theta), 0, std::sin(theta), std::cos(theta);
    return R;
}

Eigen::Matrix3d CustomParallelAnkle::_foot_rot(double pitch, double roll) const {
    return _Ry(pitch) * _Rx(roll);
}

double CustomParallelAnkle::_solve_leg_ik(double pitch, double roll, const Eigen::Vector3d& ra, const Eigen::Vector3d& rb_0, const Eigen::Vector3d& rc_0, double rod_len) const {
    Eigen::Vector3d rc = _foot_rot(pitch, roll) * rc_0;
    Eigen::Vector3d p = rc - ra;
    Eigen::Vector3d v = rb_0 - ra;
    double A = p.x() * v.x() + p.z() * v.z();
    double B = p.x() * v.z() - p.z() * v.x();
    double C = 0.5 * (p.squaredNorm() + v.squaredNorm() - rod_len * rod_len) - p.y() * v.y();
    double D = std::sqrt(A * A + B * B);
    if (std::abs(C) > D) return 0.0;
    double alpha = std::atan2(B, A);
    double beta = std::acos(C / D);
    double th1 = alpha + beta;
    double th2 = alpha - beta;
    return (std::abs(th1) < std::abs(th2)) ? th1 : th2;
}

Eigen::Matrix2d CustomParallelAnkle::_calc_leg_jac(double pitch, double roll, double th1, double th2,
                              const Eigen::Vector3d& ra1, const Eigen::Vector3d& rb1_0, const Eigen::Vector3d& rc1_0,
                              const Eigen::Vector3d& ra2, const Eigen::Vector3d& rb2_0, const Eigen::Vector3d& rc2_0) const {
    Eigen::Matrix2d Jc;
    Eigen::Matrix3d foot_rot = _foot_rot(pitch, roll);
    const Eigen::Vector3d* ra_arr[2] = {&ra1, &ra2};
    const Eigen::Vector3d* rb0_arr[2] = {&rb1_0, &rb2_0};
    const Eigen::Vector3d* rc0_arr[2] = {&rc1_0, &rc2_0};
    double th_arr[2] = {th1, th2};

    for (int i = 0; i < 2; ++i) {
        Eigen::Vector3d rb = *ra_arr[i] + _Ry(th_arr[i]) * (*rb0_arr[i] - *ra_arr[i]);
        Eigen::Vector3d rc = foot_rot * (*rc0_arr[i]);
        double D = Eigen::Vector3d(0, 1, 0).dot((rb - *ra_arr[i]).cross(rc - rb));
        Eigen::Vector3d K = rc.cross(rc - rb);
        if (std::abs(D) < 1e-6) D = (D > 0 ? 1e-6 : -1e-6);
        Jc(i, 0) = K.y() / D;
        Jc(i, 1) = (K.x() * std::cos(pitch) - K.z() * std::sin(pitch)) / D;
    }
    return Jc;
}

void CustomParallelAnkle::_solve_leg_fk(double th1, double th2,
                   const Eigen::Vector3d& ra1, const Eigen::Vector3d& rb1_0, const Eigen::Vector3d& rc1_0, double rod1_len,
                   const Eigen::Vector3d& ra2, const Eigen::Vector3d& rb2_0, const Eigen::Vector3d& rc2_0, double rod2_len,
                   double& pitch, double& roll) const {
    for (int i = 0; i < 10; ++i) {
        double curr_th1 = _solve_leg_ik(pitch, roll, ra1, rb1_0, rc1_0, rod1_len);
        double curr_th2 = _solve_leg_ik(pitch, roll, ra2, rb2_0, rc2_0, rod2_len);
        Eigen::Vector2d err(curr_th1 - th1, curr_th2 - th2);
        if (err.norm() < 1e-5) break;
        Eigen::Matrix2d Jc = _calc_leg_jac(pitch, roll, curr_th1, curr_th2, ra1, rb1_0, rc1_0, ra2, rb2_0, rc2_0);
        if (std::abs(Jc.determinant()) < 1e-6) break;
        Eigen::Vector2d delta = Jc.inverse() * err;
        pitch -= delta(0); roll -= delta(1);
    }
}

MotorSpace CustomParallelAnkle::s_to_p(const JointSpace& s_in) const {
    MotorSpace p_out;
    double L_p_int = s_in.q_a_s[0] * DIR_PITCH;
    double L_r_int = s_in.q_a_s[1] * DIR_ROLL;
    double R_p_int = s_in.q_a_s[2] * DIR_PITCH;
    double R_r_int = s_in.q_a_s[3] * DIR_ROLL;

    double L_th1 = _solve_leg_ik(L_p_int, L_r_int, L_ra1, L_rb1_0, L_rc1_0, L_rod1_len);
    double L_th2 = _solve_leg_ik(L_p_int, L_r_int, L_ra2, L_rb2_0, L_rc2_0, L_rod2_len);
    double R_th1 = _solve_leg_ik(R_p_int, R_r_int, R_ra1, R_rb1_0, R_rc1_0, R_rod1_len);
    double R_th2 = _solve_leg_ik(R_p_int, R_r_int, R_ra2, R_rb2_0, R_rc2_0, R_rod2_len);

    p_out.q_a_p[0] = L_th1 * DIR_L_UPPER;
    p_out.q_a_p[1] = L_th2 * DIR_L_LOWER;
    p_out.q_a_p[2] = R_th1 * DIR_R_UPPER;
    p_out.q_a_p[3] = R_th2 * DIR_R_LOWER;

    Eigen::Matrix2d Jc_L = _calc_leg_jac(L_p_int, L_r_int, L_th1, L_th2, L_ra1, L_rb1_0, L_rc1_0, L_ra2, L_rb2_0, L_rc2_0);
    Eigen::Matrix2d Jc_R = _calc_leg_jac(R_p_int, R_r_int, R_th1, R_th2, R_ra1, R_rb1_0, R_rc1_0, R_ra2, R_rb2_0, R_rc2_0);

    Eigen::Vector2d v_p_L = Jc_L * Eigen::Vector2d(s_in.qdot_a_s[0]*DIR_PITCH, s_in.qdot_a_s[1]*DIR_ROLL);
    Eigen::Vector2d v_p_R = Jc_R * Eigen::Vector2d(s_in.qdot_a_s[2]*DIR_PITCH, s_in.qdot_a_s[3]*DIR_ROLL);
    p_out.qdot_a_p[0] = v_p_L(0) * DIR_L_UPPER;
    p_out.qdot_a_p[1] = v_p_L(1) * DIR_L_LOWER;
    p_out.qdot_a_p[2] = v_p_R(0) * DIR_R_UPPER;
    p_out.qdot_a_p[3] = v_p_R(1) * DIR_R_LOWER;

    Eigen::Vector2d tau_s_L(s_in.tor_a_s[0]*DIR_PITCH, s_in.tor_a_s[1]*DIR_ROLL);
    Eigen::Vector2d tau_s_R(s_in.tor_a_s[2]*DIR_PITCH, s_in.tor_a_s[3]*DIR_ROLL);
    Eigen::Vector2d tau_p_L, tau_p_R;

    if (std::abs(Jc_L.determinant()) > 1e-6) tau_p_L = Jc_L.transpose().inverse() * tau_s_L;
    else tau_p_L.setZero();
    
    if (std::abs(Jc_R.determinant()) > 1e-6) tau_p_R = Jc_R.transpose().inverse() * tau_s_R;
    else tau_p_R.setZero();

    p_out.tor_a_p[0] = tau_p_L(0) * DIR_L_UPPER;
    p_out.tor_a_p[1] = tau_p_L(1) * DIR_L_LOWER;
    p_out.tor_a_p[2] = tau_p_R(0) * DIR_R_UPPER;
    p_out.tor_a_p[3] = tau_p_R(1) * DIR_R_LOWER;

    return p_out;
}

JointSpace CustomParallelAnkle::p_to_s(const MotorSpace& p_in) const {
    JointSpace s_out;
    double L_th1_int = p_in.q_a_p[0] * DIR_L_UPPER;
    double L_th2_int = p_in.q_a_p[1] * DIR_L_LOWER;
    double R_th1_int = p_in.q_a_p[2] * DIR_R_UPPER;
    double R_th2_int = p_in.q_a_p[3] * DIR_R_LOWER;

    double L_p_int = 0.0, L_r_int = 0.0, R_p_int = 0.0, R_r_int = 0.0;
    _solve_leg_fk(L_th1_int, L_th2_int, L_ra1, L_rb1_0, L_rc1_0, L_rod1_len, L_ra2, L_rb2_0, L_rc2_0, L_rod2_len, L_p_int, L_r_int);
    _solve_leg_fk(R_th1_int, R_th2_int, R_ra1, R_rb1_0, R_rc1_0, R_rod1_len, R_ra2, R_rb2_0, R_rc2_0, R_rod2_len, R_p_int, R_r_int);

    s_out.q_a_s[0] = L_p_int * DIR_PITCH;
    s_out.q_a_s[1] = L_r_int * DIR_ROLL;
    s_out.q_a_s[2] = R_p_int * DIR_PITCH;
    s_out.q_a_s[3] = R_r_int * DIR_ROLL;

    Eigen::Matrix2d Jc_L = _calc_leg_jac(L_p_int, L_r_int, L_th1_int, L_th2_int, L_ra1, L_rb1_0, L_rc1_0, L_ra2, L_rb2_0, L_rc2_0);
    Eigen::Matrix2d Jc_R = _calc_leg_jac(R_p_int, R_r_int, R_th1_int, R_th2_int, R_ra1, R_rb1_0, R_rc1_0, R_ra2, R_rb2_0, R_rc2_0);

    Eigen::Vector2d v_p_L(p_in.qdot_a_p[0]*DIR_L_UPPER, p_in.qdot_a_p[1]*DIR_L_LOWER);
    Eigen::Vector2d v_p_R(p_in.qdot_a_p[2]*DIR_R_UPPER, p_in.qdot_a_p[3]*DIR_R_LOWER);
    Eigen::Vector2d v_s_L, v_s_R;

    if (std::abs(Jc_L.determinant()) > 1e-6) v_s_L = Jc_L.inverse() * v_p_L;
    else v_s_L.setZero();
    
    if (std::abs(Jc_R.determinant()) > 1e-6) v_s_R = Jc_R.inverse() * v_p_R;
    else v_s_R.setZero();

    s_out.qdot_a_s[0] = v_s_L(0) * DIR_PITCH;
    s_out.qdot_a_s[1] = v_s_L(1) * DIR_ROLL;
    s_out.qdot_a_s[2] = v_s_R(0) * DIR_PITCH;
    s_out.qdot_a_s[3] = v_s_R(1) * DIR_ROLL;

    Eigen::Vector2d tau_s_L = Jc_L.transpose() * v_p_L; // 这里利用内部tau向量
    Eigen::Vector2d tau_s_R = Jc_R.transpose() * v_p_R;

    s_out.tor_a_s[0] = tau_s_L(0) * DIR_PITCH;
    s_out.tor_a_s[1] = tau_s_L(1) * DIR_ROLL;
    s_out.tor_a_s[2] = tau_s_R(0) * DIR_PITCH;
    s_out.tor_a_s[3] = tau_s_R(1) * DIR_ROLL;

    return s_out;
}