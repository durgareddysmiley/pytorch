# Knowledge Distillation Pipeline with PyTorch & Streamlit

This project implements a Knowledge Distillation pipeline for the CIFAR-10 dataset, compressing a large teacher model (ResNet-18) into a smaller, efficient student model. It also includes a Streamlit application to visualize "dark knowledge"—the nuances in probability distributions that represent inter-class similarities.

## 🚀 Quick Start

Ensure you have Docker and Docker Compose installed.

1.  **Clone the repository** and navigate to the root directory.
2.  **Run the application**:
    ```bash
    docker-compose up --build
    ```
3.  **Access the Dashboard**: Open [http://localhost:8501](http://localhost:8501) in your browser.

## 🧠 Core Concepts

- **Teacher Model**: A ResNet-18 model trained on CIFAR-10 (>85% target accuracy).
- **Student Model**: A custom 2-layer CNN optimized to be 5-10x smaller than the teacher.
- **Distillation Loss**: A combination of standard Cross-Entropy (hard labels) and Temperature-scaled KL Divergence (soft targets/dark knowledge).
- **Temperature Scaling**: Used to "soften" the teacher's output distribution, revealing how it generalizes between similar classes.

## 🏗️ Project Structure

- `src/`: Core logic
  - `models.py`: Architecture definitions.
  - `train_teacher.py`: Baseline training.
  - `distillation.py`: Custom loss and distillation loop.
  - `sweep.py`: Hyperparameter grid search for $T$ and $\alpha$.
  - `app.py`: Streamlit visualization.
- `output/`: Artifacts (checkpoints, metrics, sweep results).
- `Dockerfile` & `docker-compose.yml`: Containerization logic.
- `submission.json`: Explicit artifact paths for evaluation.

## 📊 Evaluation & Metrics

The pipeline automatically saves:
1.  `teacher_model.pth` & `teacher_metrics.json`
2.  `best_student_model.pth` & `best_student_metrics.json`
3.  `sweep_results.csv` (25 combinations of $T \in \{1, 2, 4, 8, 16\}$ and $\alpha \in \{0.0, 0.3, 0.5, 0.7, 1.0\}$).

## 🛠️ Requirements

- Python 3.10+
- PyTorch & Torchvision
- Streamlit
- Plotly
- Docker & Docker Compose
