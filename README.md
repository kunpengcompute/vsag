# vsag介绍

简体中文|[English](./README_en.md)

本文档介绍vsag，并提供学习文档与版本说明入口，适用于需要使用vsag的用户。

## 最新消息

\[2026-12-30\]：vsag基于hgraph索引实现RaBitQ 4bit查表、预处理阶段Computer对象池化复用、BFS图序底库重排、sq8和sq8_uniform batch4距离计算优化。

## 项目介绍

vsag是蚂蚁开源的高性能C++向量索引库，用于近似最近邻搜索。vsag将算法、量化、数据单元、IO等模块进行解耦，支持自由组合，其主推算法为hgraph图算法。鲲鹏vsag基于开源vsag代码做侵入式修改，保持原有接口不变，基于hgraph索引实现RaBitQ 4bit查表、预处理阶段Computer对象池化复用、BFS图序底库重排、sq8和sq8_uniform batch4距离计算优化。

## 目录结构

代码仓目录结构如下：

```text
vsag/
├─ 0001-vsag_1.0.0-optimize-rabitq_sq8.patch      // 优化补丁
├─ README.md                                      // 项目介绍
├─ LICENSE                                        // 仓库许可证
└── docs
   ├── LICENSE                                    // 文档许可证
   └── zh
      ├── menu_vsag.md                            // 文档目录
      ├── feature_introduction.md                 // 特性介绍
      ├── best_practices.md                       // 最佳实践
      ├── installation_guide.md                   // 安装指南
      ├── quick_start.md                          // 快速入门
      ├── release_notes.md                        // 版本说明书
      └── faq.md                                  // 常见问题
```

## 特性介绍

本文档所述版本为基于vsag v1.0.0的鲲鹏平台优化版本，在开源代码基础上应用了鲲鹏优化补丁。包含4项优化：RaBitQ 4bit查表、预处理阶段Computer对象池化复用、BFS图序底库重排、SQ8和SQ8 Uniform batch4距离计算，各优化点的原理与开启条件参见《[特性介绍](./docs/zh/feature_introduction.md)》。

与标准版相比，优化版本保持对外公共API不变，改动集中在库内部的搜索与距离计算路径，主要差异如下：

- **适用范围**：优化面向采用RaBitQ 1bit粗排与SQ8或SQ8 Uniform精排组合的hgraph索引，其他索引或量化组合不受影响。
- **开启方式**：Computer对象池化复用默认生效；SQ8和SQ8 Uniform batch4距离计算在索引采用SQ8或SQ8 Uniform量化时自动生效；RaBitQ 4bit查表需在index_param中设置`"rabitq_enable_batch": true`；BFS图序底库重排在索引加载后自动执行。
- **平台依赖**：RaBitQ 4bit查表需ARM平台且CPU支持SVE2+SVE-bitperm；BFS图序底库重排及batch4距离计算的SVE路径在SVE分支生效。不满足条件的硬件自动回退到通用实现，功能与标准版一致。

在鲲鹏平台使用该版本的原因是：鲲鹏处理器提供SVE2、点积等向量指令，上述优化可充分利用其向量寄存器和指令级并行能力，提升距离计算吞吐并降低搜索时延。测试与参数调优方法参见[最佳实践](./docs/zh/best_practices.md)。

## 版本说明

关于vsag的版本更新情况请参见《[版本说明书](./docs/zh/release_notes.md)》。

## 学习文档

| 学习文档名称 | 学习文档简介 |
| ------------ | ------------ |
| 《[特性介绍](./docs/zh/feature_introduction.md)》 | 介绍vsag的主要特性。 |
| 《[最佳实践](./docs/zh/best_practices.md)》 | 提供vsag的测试方法。 |
| 《[安装指南](./docs/zh/installation_guide.md)》 | 提供vsag源码编译安装方法的详细指导。 |
| 《[快速入门](./docs/zh/quick_start.md)》 | 提供vsag的快速入门指导。 |
| 《[版本说明书](./docs/zh/release_notes.md)》 | 提供vsag发布版本的基础信息和特性更新信息。 |
| 《[常见问题](./docs/zh/faq.md)》 | 提供vsag使用过程中遇到的常见问题及解决方法。 |

## 免责声明

此代码仓计划参与vsag开源组件，编码风格遵照开源软件，继承开源软件安全设计，不破坏开源软件设计及编码风格和方式。软件的任何漏洞与安全问题，均由相应的上游社区根据其漏洞和安全响应机制解决。请密切关注上游社区发布的通知和版本更新。鲲鹏计算社区对软件的漏洞及安全问题不承担任何责任。

## License

vsag采用Apache 2.0 License许可证授权，支持修改代码和再开源。详见[LICENSE](./LICENSE)文件。

本项目的文档适用CC-BY 4.0许可证，具体请参见[LICENSE](./docs/LICENSE)文件。

## 贡献声明

欢迎大家为社区做贡献，如果使用过程中有任何问题或建议，或者需要反馈特性需求和bug报告，可以提交[Issues](https://gitcode.com/boostkit/community/blob/master/docs/contributor/issue-submit.md)联系我们，具体贡献方法可参考[贡献指南](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md)。同时也欢迎大家在[讨论专区](https://gitcode.com/boostkit/community/discussions)展开讨论交流。感谢您的支持。

## 致谢

感谢来自社区的每一个PR，欢迎贡献vsag！
