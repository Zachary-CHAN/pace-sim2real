// XCBOT regression reference with 71 mm lateral foot ball spacing, SI units.
// Motor zero assumes the near-horizontal closed assembly at zero pitch and roll.
// Hardware offsets are unknown.
#include "CustomParallelAnkle.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
constexpr double crank = 0.055;
constexpr double joint_limit = 0.8;
constexpr double max_condition = 10000;

// Intersect the crank circle in the shaft-normal plane with the rod sphere.
// A is the point on the shaft at the crank ball's Y coordinate.
Eigen::Vector3d closedBall(const Eigen::Vector3d& a, const Eigen::Vector3d& c, double length) {
    const Eigen::Vector3d p = c - a;
    const Eigen::Vector2d projected(p.x(), p.z());
    const double distance = projected.norm();
    const double along = (p.squaredNorm() + crank * crank - length * length) / (2 * distance);
    if (!(std::abs(along) < crank)) throw std::domain_error("Invalid ankle assembly");
    const Eigen::Vector2d u = projected / distance;
    const Eigen::Vector2d v = along * u + std::sqrt(crank * crank - along * along)
                                      * Eigen::Vector2d(u.y(), -u.x());
    return a + Eigen::Vector3d(v.x(), 0.0, v.y());
}
}  // namespace

// ================= 方向映射定义 =================
const double DIR_L_UPPER = -1.0; 
const double DIR_L_LOWER =  1.0; 
const double DIR_R_UPPER =  1.0; 
const double DIR_R_LOWER = -1.0; 

const double DIR_PITCH =  1.0; 
const double DIR_ROLL  = 1.0; 
// ===============================================

CustomParallelAnkle::CustomParallelAnkle() {
    L_rod1_len = R_rod1_len = 0.277;
    L_rod2_len = R_rod2_len = 0.1645;
    L_ra1 << -0.003, -0.051, 0.27668;
    L_ra2 << -0.006,  0.051, 0.16368;
    L_rc1_0 << -0.058, -0.0355, 0.0;
    L_rc2_0 << -0.061,  0.0355, 0.0;
    L_rb1_0 = closedBall(L_ra1, L_rc1_0, L_rod1_len);
    L_rb2_0 = closedBall(L_ra2, L_rc2_0, L_rod2_len);

    Eigen::Vector3d mirror(1.0, -1.0, 1.0);
    R_ra1 = L_ra1.cwiseProduct(mirror);
    R_rb1_0 = L_rb1_0.cwiseProduct(mirror);
    R_rc1_0 = L_rc1_0.cwiseProduct(mirror);
    
    R_ra2 = L_ra2.cwiseProduct(mirror);
    R_rb2_0 = L_rb2_0.cwiseProduct(mirror);
    R_rc2_0 = L_rc2_0.cwiseProduct(mirror);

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
    if (!(std::abs(pitch) <= joint_limit && std::abs(roll) <= joint_limit))
        throw std::domain_error("Joint limit exceeded");
    Eigen::Vector3d rc = _foot_rot(pitch, roll) * rc_0;
    Eigen::Vector3d p = rc - ra;
    Eigen::Vector3d v = rb_0 - ra;
    double A = p.x() * v.x() + p.z() * v.z();
    double B = p.x() * v.z() - p.z() * v.x();
    double C = 0.5 * (p.squaredNorm() + v.squaredNorm() - rod_len * rod_len) - p.y() * v.y();
    double D = std::sqrt(A * A + B * B);
    if (D < 1e-12 || std::abs(C) > D + 1e-12)
        throw std::domain_error("Unreachable linkage pose");
    const double alpha = std::atan2(B, A);
    const double beta = std::acos(std::max(-1.0, std::min(1.0, C / D)));
    const double branch = v.cross(rc_0 - ra).y();
    const double theta = alpha - std::copysign(beta, branch);
    return std::atan2(std::sin(theta), std::cos(theta));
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
        if (std::abs(D) < 1e-10) throw std::domain_error("Singular crank");
        Jc(i, 0) = K.y() / D;
        Jc(i, 1) = (K.x() * std::cos(pitch) - K.z() * std::sin(pitch)) / D;
    }
    // For a 2x2 matrix the squared Frobenius norm divided by |det|
    // equals the 2-norm condition number plus its reciprocal.
    if (!Jc.allFinite() || Jc.squaredNorm() >= (max_condition + 1 / max_condition) * std::abs(Jc.determinant()))
        throw std::domain_error("Singular transmission");
    return Jc;
}

void CustomParallelAnkle::_solve_leg_fk(double th1, double th2,
                   const Eigen::Vector3d& ra1, const Eigen::Vector3d& rb1_0, const Eigen::Vector3d& rc1_0, double rod1_len,
                   const Eigen::Vector3d& ra2, const Eigen::Vector3d& rb2_0, const Eigen::Vector3d& rc2_0, double rod2_len,
                   double& pitch, double& roll) const {
    if (!(std::abs(th1) <= std::acos(-1.0) && std::abs(th2) <= std::acos(-1.0)))
        throw std::domain_error("Motor angle outside assembly branch");
    // Solve the two squared rod-length constraints directly. The inverse
    // mapping is used only to reject the other assembly at convergence.
    const Eigen::Vector3d balls[] = {ra1 + _Ry(th1) * (rb1_0 - ra1), ra2 + _Ry(th2) * (rb2_0 - ra2)};
    const Eigen::Vector3d feet[] = {rc1_0, rc2_0};
    const double lengths[] = {rod1_len, rod2_len};
    Eigen::Vector2d q = Eigen::Vector2d::Zero();
    for (int iter = 0; iter < 40; ++iter) {
        const Eigen::Matrix3d rotation = _foot_rot(q.x(), q.y());
        const Eigen::Vector3d roll_axis = _Ry(q.x()).col(0);
        Eigen::Vector2d residual;
        Eigen::Matrix2d jac;
        for (int i = 0; i < 2; ++i) {
            const Eigen::Vector3d c = rotation * feet[i];
            const Eigen::Vector3d rod = c - balls[i];
            residual(i) = (rod.squaredNorm() - lengths[i] * lengths[i]) * 0.5;
            jac(i, 0) = rod.dot(Eigen::Vector3d::UnitY().cross(c));
            jac(i, 1) = rod.dot(roll_axis.cross(c));
        }
        if (residual.cwiseAbs().maxCoeff() < 1e-15) {
            pitch = q.x();
            roll = q.y();
            if (std::abs(_solve_leg_ik(pitch, roll, ra1, rb1_0, rc1_0, rod1_len) - th1) > 1e-9 ||
                std::abs(_solve_leg_ik(pitch, roll, ra2, rb2_0, rc2_0, rod2_len) - th2) > 1e-9)
                throw std::domain_error("Motor angles on wrong assembly branch");
            return;
        }
        if (std::abs(jac.determinant()) < 1e-14) throw std::domain_error("Singular rod closure");
        const Eigen::Vector2d dq = jac.inverse() * residual;
        q = (q - dq * std::min(1.0, 0.15 / dq.norm())).cwiseMax(-joint_limit).cwiseMin(joint_limit);
    }
    throw std::domain_error("Forward kinematics did not converge");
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
    Eigen::Vector2d tau_p_L = Jc_L.transpose().inverse() * tau_s_L;
    Eigen::Vector2d tau_p_R = Jc_R.transpose().inverse() * tau_s_R;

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
    Eigen::Vector2d v_s_L = Jc_L.inverse() * v_p_L;
    Eigen::Vector2d v_s_R = Jc_R.inverse() * v_p_R;

    s_out.qdot_a_s[0] = v_s_L(0) * DIR_PITCH;
    s_out.qdot_a_s[1] = v_s_L(1) * DIR_ROLL;
    s_out.qdot_a_s[2] = v_s_R(0) * DIR_PITCH;
    s_out.qdot_a_s[3] = v_s_R(1) * DIR_ROLL;

    Eigen::Vector2d tau_p_L(p_in.tor_a_p[0]*DIR_L_UPPER, p_in.tor_a_p[1]*DIR_L_LOWER);
    Eigen::Vector2d tau_s_L = Jc_L.transpose() * tau_p_L; // 修正：使用电机力矩，不是速度
    Eigen::Vector2d tau_p_R(p_in.tor_a_p[2]*DIR_R_UPPER, p_in.tor_a_p[3]*DIR_R_LOWER);
    Eigen::Vector2d tau_s_R = Jc_R.transpose() * tau_p_R;

    s_out.tor_a_s[0] = tau_s_L(0) * DIR_PITCH;
    s_out.tor_a_s[1] = tau_s_L(1) * DIR_ROLL;
    s_out.tor_a_s[2] = tau_s_R(0) * DIR_PITCH;
    s_out.tor_a_s[3] = tau_s_R(1) * DIR_ROLL;

    return s_out;
}
