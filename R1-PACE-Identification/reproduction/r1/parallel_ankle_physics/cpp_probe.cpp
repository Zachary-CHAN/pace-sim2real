// Read a 4-axis position, velocity and torque per row for either reference.
#include "CustomParallelAnkle.hpp"
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
int main(int argc, char** argv) try {
  const bool forward = argc == 2 && std::string(argv[1]) == "--forward";
  if (argc != 1 && !forward) return 2;
  CustomParallelAnkle ankle;
  std::cout << std::setprecision(17);
  while (true) {
    JointSpace s{};
    if (!(std::cin >> s.q_a_s[0])) break;
    for (int i=1; i<4; ++i) std::cin >> s.q_a_s[i];
    for (auto& x : s.qdot_a_s) std::cin >> x;
    for (auto& x : s.tor_a_s) std::cin >> x;
    if (!std::cin) return 2;
    MotorSpace m = forward ? MotorSpace{s.q_a_s, s.qdot_a_s, s.tor_a_s} : ankle.s_to_p(s);
    JointSpace r = ankle.p_to_s(m);
    for (const auto* a : {&m.q_a_p, &m.qdot_a_p, &m.tor_a_p,
                          &r.q_a_s, &r.qdot_a_s, &r.tor_a_s})
      for (double x : *a) std::cout << x << ' ';
    std::cout << '\n';
  }
} catch (const std::domain_error& error) {
  std::cerr << error.what() << '\n';
  return 3;
}
