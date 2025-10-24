# MNAR-Aware Causal Inference in High-Dimensional Settings

This repository implements a quantum-inspired framework for estimating the Average Treatment Effect (ATE) under Missing Not At Random (MNAR) conditions in high-dimensional, low-sample-size (HDLSS) environments. The method integrates latent representation learning, selection-aware reweighting, and penalized empirical likelihood to achieve doubly robust estimation.

## 🔍 Overview

- **Estimator**: Doubly robust ATE estimator under MNAR
- **Latent Embedding**: Variational Autoencoder (VAE) + Graph Attention Network (GAT)
- **Selection Correction**: Inverse probability of observation weighting
- **Regularization**: SCAD (or ElasticNet) penalized empirical likelihood
- **Inference**: Finite-sample calibrated confidence intervals

## 📁 Project Structure
quantum_mnar_ate/ ├── README.md ├── requirements.txt ├── simulation/ │   ├── generate_simulation_data.py │   └── simulate_ate_estimation.ipynb ├── estimator/ │   ├── mnar_ate_estimator.py │   └── utils.py ├── data/ │   ├── load_tcga_brca.py │   ├── load_metabric.py │   ├── load_cptac_gbm.py │   └── real_data_evaluation.ipynb └── diagnostics/ ├── mnar_diagnostics.py └── sensitivity_analysis.ipynb

## 📦 Installation

```bash
git clone https://github.com/your-username/quantum_mnar_ate.git
cd quantum_mnar_ate
pip install -r requirements.txt

🚀 Usage
1. Run Simulation
cd simulation
python generate_simulation_data.py

2. Load Real Data
cd data
python load_tcga_brca.py
python load_metabric.py
python load_cptac_gbm.py

3. Estimate ATE
Open real_data_evaluation.ipynb and run the cells to compare estimators.
4. Diagnostics
Run sensitivity_analysis.ipynb for MNAR robustness checks.
. Diagnostics
Run sensitivity_analysis.ipynb for MNAR robustness checks.
📊 Datasets
- TCGA-BRCA: Breast cancer RNA-Seq data
- METABRIC: Clinical + genomic breast cancer data
- CPTAC-GBM: Glioblastoma proteomics data
📈 Performance Metrics
- Bias
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Confidence Interval Coverage
📚 Citation
If you use this codebase, please cite:
Kang, J. (2025). Penalized Empirical Likelihood for Quantum Causal Inference under MNAR. Annals of Statistics (submitted).


🧠 License
This project is released under the MIT License.
💡 Acknowledgments
This work builds on foundational contributions in MNAR-aware causal inference, semiparametric efficiency theory, and quantum epistemology. See the full paper for references and theoretical guarantees.

---


