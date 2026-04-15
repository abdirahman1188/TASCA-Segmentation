# TASCA-Segmentation

## Abstract
Deep learning-based medical image segmentation plays a crucial role in computer-aided diagnosis and treatment planning by enabling the accurate delineation of anatomical structures and pathological regions. Attention mechanisms are frequently incorporated into these models to extract salient features and highlight regions of interest. However, existing hybrid attention mechanisms typically compute channel and spatial attention sequentially passing feature maps from one attention block to the next. This sequential processing creates an information bottleneck that limits the simultaneous capture of fine-grained local details and broad global context. Consequently, spatial resolution degradation often occurs, leading to inaccurate segmentation outputs in cases with irregular anatomical structures or complex boundaries. 

To overcome this limitation, this research proposes a novel attention module utilizing three specialized, parallel processing pipelines. By concurrently computing multi-scale spatial contexts, precise local details, and channel-wise dependencies, the proposed module preserves high-resolution features while effectively capturing global context without structural degradation. 

The effectiveness of this concurrent approach is evaluated on two heterogeneous benchmarks: the CVC-ClinicDB and Brain Tumor TCGA-LGG datasets. Integrated within a U-Net architecture, the proposed module outperforms standard baselines and state-of-the-art models, achieving a highly competitive **Dice coefficient of 92.63% on CVC-ClinicDB**. Furthermore, when trained entirely from scratch on the TCGA-LGG dataset, the module demonstrates robust efficacy with a **Dice score of 89.35%**. Comparative analyses confirm that transitioning from sequential to parallel attention significantly enhances multi-scale feature representation, establishing the proposed module as a highly effective solution for complex medical image segmentation.

## Architecture Details
Here are the structural diagrams of the modules used in the proposed network:

### Atrous block
![Atrous Block](Images/Atrous.drawio.png)

### Channel block
![Channel Block](Images/Channel.drawio.png)

### Spatial block
![Spatial Block](Images/Spatial.drawio.png)

## Repository Structure
- `train_tcga_lgg.ipynb`: Training and evaluation notebook for the Brain Tumor TCGA-LGG dataset (trained from scratch).
- `train_cvc_clinic.py`: Training script for the CVC-ClinicDB dataset (utilizing transfer learning / pretrained weights).
- Custom loss functions and metrics (e.g., Structure-Aware Loss, Focal Tversky Loss, Per-Image Macro Metrics).

## Methodology Update
All reported metrics (Dice, IoU, Sensitivity, Specificity, Accuracy) are strictly computed on a **per-slice basis (macro-averaging)** to ensure equal weighting of all test images and prevent large anomalies from skewing results. Training combines batch-level loss for gradient stability with rigorous morphological post-processing and thresholding determined via validation grid search.

## How to Run
To execute the training script for the CVC-ClinicDB dataset and save the terminal output to a log file, run the following command. The `QT_QPA_PLATFORM=offscreen` variable is exported to prevent GUI display errors when generating matplotlib visualizations on headless servers:

```bash
export QT_QPA_PLATFORM='offscreen'
python3 train_cvc_clinic.py | tee training_log.txt
```
