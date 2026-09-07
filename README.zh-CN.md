# FedTSI 使用说明

论文 **FedTSI: Sparse Task-Semantic Interface for Model-Heterogeneous Federated
Learning** 的配套代码。[English README](README.md)

所有实验使用 `python -m fedtsi` 启动，参数放在 `configs/` 下的 YAML 文件中。
核心实现沿用历史类名 `FedAdaMaskVIB`。

## 安装与启动

使用 Python 3.9，在仓库根目录执行。Linux GPU 环境示例：

```bash
git clone https://github.com/jeckony/fedtsi.git
cd fedtsi
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python scripts/check_install.py
export FEDVIB_DATA_ROOT="/你的绝对路径/federated-data"

python -m fedtsi list
python -m fedtsi validate --config configs/experiments/fedtsi_cifar100_dirichlet.yaml
python -m fedtsi run --config configs/experiments/fedtsi_cifar100_dirichlet.yaml
python -m fedtsi run --config configs/experiments/fedtsi_cifar100_dirichlet.yaml --execute
```

最后一条命令开始训练；不加 `--execute` 只预览命令。`validate` 检查配置，
`check_install.py` 检查训练依赖导入和全部实验配置，显示版本及 CUDA 可用性，不训练、不读取数据。
正式执行前才检查数据目录。训练日志写入打印出的运行目录中的 `console.log`。
Windows 和 CPU 安装命令见[环境说明](docs/ENVIRONMENT.md)。

## 数据和参数

数据根目录下面放 `Cifar10_practical`、`Cifar10_pathological`、
`Cifar100_practical`、`Cifar100_pathological` 或 `WISDM`，只需准备要运行的数据集。
每个数据集包含 `config.json` 和 `train/val/test` 三个目录，客户端文件名为
`0.npz`、`1.npz` 等。已有数据可以直接使用；训练入口不会重新划分。
首次准备数据见[数据说明](docs/DATASETS.md)。

修改 GPU、种子或数据路径时，在 `configs/experiments/` 新建自己的配置，例如：

```yaml
extends: fedtsi_cifar100_dirichlet.yaml
name: my_run
runtime:
  device_id: "0"
  seed: 0
data:
  data_root: /你的绝对路径/federated-data
```

使用 `--config configs/experiments/my_run.yaml --execute` 启动。
Windows 路径可写成 `F:/datasets/federated-data`。
也可以用 `--set runtime.seed=1` 覆盖单个参数。

## 其他实验和输出

- 方法和数据集组合：运行 `python -m fedtsi list` 查看配置。
- 异构模型比较：[运行说明](docs/HETEROGENEITY.md)。
- 消融、Top-K、通信预算和容量匹配：[运行说明](docs/CONTROLS.md)。
- 输出位置：`results/runs/<实验名>/<时间戳>/`；使用
  `python -m fedtsi summarize --run-dir <运行目录>` 查看结果。
- 核心代码：[客户端](system/flcore/clients/clientadamaskvib.py)、
  [服务器](system/flcore/servers/serveradamaskvib.py)、
  [模型](system/flcore/trainmodel/models.py)。

WISDM 的原始生成脚本产生 102 个客户端；论文的 72 客户端配置需要已有的对应划分，
本仓库不推测缺失的筛选名单。新增配置明确给出复现设置，但不代表恢复了缺失的历史调参
记录或验证了论文数值。具体区别见[实验说明](docs/REPRODUCIBILITY.md)。

论文引用见 [CITATION.bib](CITATION.bib)，框架及基线来源见
[THIRD_PARTY.md](THIRD_PARTY.md)。
