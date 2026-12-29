# Local assets / 本地资产

Run from an installed BaoIAD environment. Use trusted checkouts and verify the revision and weight provenance before preparing assets. The commands read local files only. They do not download weights or fit a detector.

请先独立核实上游版本和权重来源。以下命令仅读取本地文件，不下载权重，不拟合模型。

## Source checkouts / 作者源码

```bash
python -m baoiad.deploy.source_manifest --help
python -m baoiad.deploy.source_manifest uniad
python -m baoiad.deploy.source_manifest uniad third_party/UniAD assets/uniad
```

The second command prints the repository, revision, required files and digest. Run the third with a new destination. Set the source directory to `assets/uniad/source` and use the printed file for the manifest. Some runtimes read it directly inside the source directory. Keep tokenizer and prompt files at the paths shown by the profile. Use the same procedure for AA-CLIP (`aaclip`), INP-Former (`inpformer`) and other listed profiles. For Amazon PatchCore the `patchcore-index` input is the extracted release tree with the actual index files.

第二条命令列出仓库、版本、文件和摘要。第三条将所需文件复制到新目录并核验内容。源码路径设为 `assets/uniad/source`，清单路径使用命令打印的文件。部分模型直接读取源码目录内的清单。分词器、提示权重等须按清单所列相对路径放置。Amazon PatchCore 的 `patchcore-index` 使用含真实索引的解压目录。

## Fitted state / 拟合状态

```bash
python -m baoiad.deploy.state_manifest mhpatchcore inputs.json state.json
```

Paths in the input JSON are relative to its directory. Use the printed digest as `scope_sha256` when loading the state. Never accept a digest supplied by an untrusted bundle. Keep the input JSON outside distributed packages.

输入 JSON 使用相对其所在目录的路径。将命令打印的可信摘要作为 `scope_sha256`，输入文件留在本地。请勿直接信任来历不明的部署包提供的摘要。

| Kind / 类型 | Input keys / 输入字段 |
| --- | --- |
| `source` | `checkout`, `commit` (verified Git revision). Write `AUTHOR_SOURCE_MANIFEST.json` in the checkout for RAD and SuperADD. |
| `mhpatchcore` | `source`, `weight`, `fitted` (one directory per category). |
| `rad` | `source`, `weight`, `bank`, `integrity` (bank metadata file), `class_order` (ordered names). |
| `superadd` | `author`, `dinov3` (source roots), `cases` (each of the eight category names maps to `bank` and `settings` paths). |
| `anovl` | `dataset` (`mvtec` or `visa`), `class_order`, `dataset_view`, `examples` (normal training images with relative `id` and `category`). Pass `dataset_view` separately to `export_anovl` for graph capture. Use the same digest for export and loading. |
| `anomalydino` | `category`, `model`, `array` (`bank.npy`), `index` (`bank.faiss`), `view_row_counts` (eight support rotations). Write `receipt.json` in the asset root and set `bank_receipt_sha256`. |

AnomalyDINO uses GPU FAISS and local `author/` and `dinov2/` checkouts under the asset root. Provide `image_sha256`, `defect_type`, `cls_name` and, for masks, `mask_sha256` in the input records. Use batch size one. The fitted bank must match the support data and preprocessing used to obtain it.

AnomalyDINO 需要 GPU FAISS 和资产目录下的 `author/`、`dinov2/` 源码。每条记录提供图像摘要、缺陷类型、类别及对应掩码摘要，每批一张。拟合库必须与原支持样本和预处理一致。
