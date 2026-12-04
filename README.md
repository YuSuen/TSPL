## [Two-Stage Prompt Learning: A Unified Framework for Person Re-Identification without Clothes Priors](https://doi.org/10.1109/TMM.2026.3753152)

### Pipeline

![framework](assets/pipeline.png)

### Installation

```
conda create -n clipreid python=3.8

conda activate clipreid

conda install pytorch==1.8.0 torchvision==0.9.0 torchaudio==0.8.0 cudatoolkit=10.2 -c pytorch

pip install yacs

pip install timm

pip install scikit-image

pip install tqdm

pip install ftfy

pip install regex
```

### Prepare Dataset

Download the datasets ([PRCC](https://www.isee-ai.cn/~yangqize/clothing.html), [LTCC](https://naiq.github.io/LTCC_Perosn_ReID.html), [VC-Clothes](https://wanfb.github.io/dataset), [DeepChange](https://github.com/PengBoXiangShang/deepchange), [LaST](https://sites.google.com/view/personreid)), and then unzip them to `your_dataset_dir`.

### Training

Running ViT-based model for LTCC, you need to modify the bottom of configs/person/vit_clipreid_384.yml to

```
DATASETS:

   NAMES: ('ltcc')

   ROOT_DIR: ('your_dataset_dir')

OUTPUT_DIR: 'your_output_dir'
```

then run

```
CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/person/vit_clipreid_384.yml
```

### Evaluation

Before running, set `TEST.WEIGHT` under the `TEST` section of the YAML config file to your trained checkpoint, for example in `configs/person/vit_clipreid_384.yml`:

```yaml
TEST:
  WEIGHT: 'your_trained_checkpoints_path'
```

Use `--test_mode` to choose the evaluation setting:

| Mode | Description |
| --- | --- |
| `GEN` | General/Unknown setting |
| `CC` | Clothes Changed setting |
| `SC` | Same Clothes setting |
| `ALL` | Run GEN, CC and SC sequentially (default) |

For example, to evaluate the clothes-changing setting on LTCC:

```
python eval.py --config_file configs/person/vit_clipreid_384.yml --test_mode CC
```

Omit `--test_mode` to run all settings.

### Acknowledgement

Codebase from [CLIP-ReID](https://github.com/Syliz517/CLIP-ReID).

### Citation

If you use this code for your research, please cite

```
@Article{xiao11793882,
  author  = {Xiao, Yuxuan and Zhang, Shanshan and Liao, Shengcai and Yang, Jian},
  journal = {IEEE Transactions on Multimedia},
  title   = {Two-Stage Prompt Learning: A Unified Framework for Person ReID without Clothing Hypothesis},
  year    = {2026},
  doi     = {https://doi.org/10.1109/TMM.2026.3753152},
}
```
