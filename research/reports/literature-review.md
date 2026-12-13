# Literature review — initial evidence, 2026-12-13

## Dataset provenance and use

Tobacco3482 contains 3,482 scanned pages in ten categories. The selected mirror documents 2,782 train and 700 test pages; these mirror-specific assignments are retained as provenance, not treated as the only official split. See https://huggingface.co/datasets/sasa3396/tobacco3482/blob/main/dataset_infos.json and https://huggingface.co/datasets/sasa3396/tobacco3482/blob/main/tobacco3482.py. Original collection: https://www.industrydocuments.ucsf.edu/tobacco/about/overview/. The mirror metadata points to UCSF copyright guidance: https://www.industrydocuments.ucsf.edu/help/copyright/. Do not assume Apache licensing of a loader grants rights to the underlying scans. Copyright and privacy clearance for redistribution remain unresolved; do not publish raw pages, OCR or model artifacts by default.

Original dataset reference listed by the mirror: Kumar, Ye and Doermann (2014), Structural similarity for document image classification and retrieval, Pattern Recognition Letters 43, 119–126.

## Evidence and design implications

| Study | Implication |
|---|---|
| Audebert et al. (2019), Multimodal deep networks, https://arxiv.org/abs/1907.06370 | Compare visual and textual baselines before fusion. |
| Ferrando et al. (2020), Improving Accuracy and Speeding Up Document Image Classification, https://pmc.ncbi.nlm.nih.gov/articles/PMC7302855/ | Compare lightweight CNN transfer learning and inference cost. |
| Analyzing the potential of active learning (2023), https://doi.org/10.1007/s10032-023-00429-8 | Address imbalance and investigate uncertainty-driven human review; active learning is distinct from selective classification. |
| The Reality of High Performing Deep Learning Models (2024), https://ieeexplore.ieee.org/document/10591981/ | XAI may reveal dataset-specific shortcuts, including document IDs. |
| Spurious Cues in RVL-CDIP and Tobacco3482 (2025), https://dblp.org/rec/conf/doceng/LarsonDVCPL25.html | Compare performance with and without archival ID stamps where feasible. |

The QS-OCR project documents overlap between Tobacco3482 and RVL-CDIP: https://github.com/Quicksign/ocrized-text-dataset. Use generic ImageNet weights in the primary comparison; document any external pretraining and audit overlap before reporting an RVL-CDIP-pretrained result.

## Proposed archive taxonomy

Corporate archive service: Letter → correspondence; Resume → personnel; Scientific → research; ADVE → advertising; Email and Memo → internal/external communications; Report → reporting; News → press; Form → administrative records; Note → notes. The model retains ten distinct labels; archive categories may be many-to-one. This mapping is a proposal to review with the team.

## Experimental protocol

Use common deterministic group-aware splits, target 70/10/20; record actual ratios. Compare majority baseline, HOG + SVM, custom CNN, ImageNet-pretrained ResNet18 or EfficientNet-B0; OCR + TF-IDF/SVM and late fusion follow. Select with validation macro F1; test only frozen models. Report accuracy, class precision/recall/F1, confusion matrix, latency, calibration and selective risk/coverage. Avoid comparing literature accuracies directly across different splits/pretraining.

EDA and duplicate groups are heuristic: dHash may miss transformations or join similar layouts. Review candidate groups and mixed labels locally before freezing a split. Page-level source paths cannot establish all original document-family relationships. Investigate missing group identifiers and record this limitation. No experimental metrics have yet been measured.
