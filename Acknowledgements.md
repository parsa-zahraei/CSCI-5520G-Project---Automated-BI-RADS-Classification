# Acknowledgements

## EMGANet architecture and implementation

This project builds on the EMGANet architecture and publicly released research implementation by Jin Huang, Yazhao Mao, Jingwen Deng, Zhaoyi Ye, Yimin Zhang, Jingwen Zhang, Lan Dong, Hui Shen, Jinxuan Hou, Yu Xu, Xiaoxiao Li, Sheng Liu, Du Wang, Shengrong Sun, Liye Mei, and Cheng Lei. The segmentation code in `EMGANet_BUS_BRA` adapts their implementation for the BUS-BRA dataset. The original architecture and upstream components are credited to their respective authors.

**References:** 

1. J. Huang et al., "EMGANet: Edge-Aware Multi-Scale Group-Mix Attention Network for Breast Cancer Ultrasound Image Segmentation," in IEEE Journal of Biomedical and Health Informatics, doi: 10.1109/JBHI.2025.3546345.

2. Li Y, Huang J, Zhang Y, et al. Dual branch segment anything model‐transformer fusion network for accurate breast ultrasound image segmentation[J]. Medical Physics.


**Original implementation:** [huangjin520/EMGANet](https://github.com/huangjin520/EMGANet).

Project adaptations include BUS-BRA data loading and split handling, an explicit cross-entropy plus foreground soft Dice objective (`ce_dice_v1`), training/evaluation and checkpoint-recovery utilities, and downstream classifier integration.

## BUS-BRA dataset and classification preprocessing

This project utilizes the BUS-BRA dataset created by Wilfrido Gómez-Flores, Maria Julia Gregorio-Calas, and Wagner Coelho de Albuquerque Pereira, and adapts its corresponding research code. The ROI classifier's preprocessing was adapted from the authors' MATLAB classification implementation, with documented changes for PyTorch/TorchVision, multiclass evaluation, and numerical interpolation behavior.

**References:**

3. Wilfrido Gómez-Flores, Maria Julia Gregorio-Calas, and Wagner Coelho de Albuquerque Pereira, "BUS-BRA: A Breast Ultrasound Dataset for Assessing Computer-aided Diagnosis Systems," Medical Physics, vol. 51, no. 4, pp. 3110-3123, 2024. (DOI http://doi.org/10.1002/mp.16812).

**Dataset:** [BUS-BRA: A breast ultrasound dataset with BI-RADS categories](https://doi.org/10.5281/zenodo.8231412).

**Accompanying source code:** [wgomezf/BUS-BRA](https://github.com/wgomezf/BUS-BRA).

This project used a separately constructed, frozen case-disjoint training/validation/test partition rather than the authors' supplied cross-validation folds. The ROI processing follows the documented MATLAB operation order but does not claim certified pixel-for-pixel MATLAB parity.

## Software and attribution preservation

The classifiers use TorchVision's ResNet18 and ResNet50 implementations and their ImageNet-pretrained V1 weights. Training and analysis also rely on PyTorch and the third-party packages listed in the source requirements files.

Retain upstream copyright notices, attribution, and license files when distributing code. The BUS-BRA research-code repository supplies a GPLv3 license, retained in the classifier source folders. Dataset usage terms are provided separately in the original BUS-BRA `LICENSE.txt`; dataset attribution does not replace those terms. This acknowledgements file does not grant additional rights or replace any upstream license.

## Acknowledgement of AI Use

The technical implementation of this project was made in substantial part by a Codex agent running the GPT-6.1 Sol model by OpenAI. All architectural and experimental decisions were either prescribed by the author, or presented by the model and reviewed and accepted, or were further refined before implementation. AI assistance included dataset preperation and partitioning, code generation, debugging, and documentation scripts. The author designed and directed the experiment, examined and accepted, or further iterated on the results, and takes responsibility for the work.
