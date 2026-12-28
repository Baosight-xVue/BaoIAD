# BaoIAD 1.2.0 results / 核验结果

## [Reproduction](reproduction.csv)

One row per evaluated method. `evaluated_settings` lists configurations. The same-state columns distinguish agreement at the reported metric precision, at least one bitwise match, and bitwise matches for both image scores and pixel outputs. Check `same_state_settings_and_fields` before comparing methods.

每种方法一行。49 种方法中，22 种核对了相同模型状态下的可比指标，13 种至少一个输出逐位一致，6 种的图像分数和像素输出均逐位一致。三者有包含关系。未核验的字段不代表失败。

## [Deployment](deployment.csv)

One row per method and format. `category` and `unique_test_images` specify the test set. `components`, `execution_path`, `verification_source` and `checked_outputs` describe what ran and which outputs were compared. For CFM on Core ML and RegAD on TensorRT, the checks reuse component outputs after verifying the inputs. `runtime_scheduled_aten_blocks` identifies backends that schedule custom ATen blocks.

每种方法各选一个类别，核对该类别全部测试图像。六种格式为 TorchScript、ONNX、OpenVINO、TensorRT、Core ML 和 PaddlePaddle。146 个组合由目标运行时调度自定义 ATen 块。CFM 的 Core ML 组合和 RegAD 的 TensorRT 组合核实输入后复用已有组件输出。具体导出范围和宿主端计算因方法而异。

`images_within_tolerance_including_identical` includes bitwise matches. `atol` and `rtol` are the absolute and relative tolerances. Only rows marked `paired_correction_record=yes` support matched before/after comparisons. Empty correction fields indicate that no matched pair is reported.

容差通过数包含逐位一致的图像。仅 28 个组合提供同条件修正前后对照。空白字段表示没有配对记录，不能按零误差处理。SHA-256 字段用于核对样本清单和逐图记录。
