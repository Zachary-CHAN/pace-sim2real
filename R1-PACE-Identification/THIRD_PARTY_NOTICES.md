# 来源和许可

- 辨识方法参考 [ETH Zurich RSL 的 PACE](https://github.com/leggedrobotics/pace-sim2real) 与 [Zachary-CHAN 的 R1 分支](https://github.com/Zachary-CHAN/pace-sim2real/tree/c4312ab78d6c511fe9cfde6be896387f646ea752)。保留 PACE 的 [Apache-2.0 许可证](reproduction/r1/assets/LICENSE) 和 [NOTICE](reproduction/r1/assets/NOTICE)。本项目按 [上游提交 7ad0f45](https://github.com/leggedrobotics/pace-sim2real/tree/7ad0f45db5ed01103543ddc25a812fef61a998ab) 的拟合约定适配 XCBOT，运行时使用 Isaac Lab OVPhysX 和 MuJoCo。
- XCBOT V14 URDF 来自用户本机的 XCBOT 资产。关节执行器和显示几何从本机 SuperMimic 工作区的 mjlab_research 提取。源文件和生成文件的校验值见 [provenance.json](reproduction/r1/assets/provenance.json)。此处未对用户的模型资产另行授权。
- [CMA-ES](reproduction/r1/deps/cmaes/) 保留 CyberAgent cmaes 0.13.1 的标准 CMA 实现和 [MIT 许可证](reproduction/r1/deps/CMAES-LICENSE)，包入口仅导出 CMA。
- 并联踝 C++ 和初始几何来自用户提供的 Parallel_Ankle_Project.zip。[归档实现及当前修正版](reproduction/r1/parallel_ankle/reference/) 同时保留，用于回归测试。修正版采用用户提供的 71 mm 新方案 SolidWorks 坐标、55 mm 摇臂和 277、164.5 mm 精确球心距，并修复力矩回算误用速度变量的问题。来源见该目录的 provenance.json，未变更原有授权。
- [Parallel_Ankle_Joint](https://github.com/feidedao/Parallel_Ankle_Joint/tree/1305e884a0ddfde147272985b477952cb1cc4dc6) 提供了解析运动学与 MuJoCo 闭链对照的参考方法。新增的独立模型、求解器和验证代码按 XCBOT 编写。独立踝网格从本机 XCBOT V14 的 STL 文件拆分或原样保留，来源与哈希见 [mesh_fit.json](reproduction/r1/assets/ankle/mesh_fit.json)。
