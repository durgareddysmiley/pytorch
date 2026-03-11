import torch
import pandas as pd
import json
import os
from distillation import train_student
from models import TeacherModel, StudentModel, get_model_params

def run_sweep():
    temperatures = [1, 2, 4, 8, 16]
    alphas = [0.0, 0.3, 0.5, 0.7, 1.0]
    
    results = []
    best_acc = -1.0
    best_params = {}
    best_model = None

    os.makedirs("output/student", exist_ok=True)

    print("Starting Hyperparameter Sweep...")
    for t in temperatures:
        for a in alphas:
            print(f"Testing T={t}, alpha={a}")
            acc, model = train_student(t, a, epochs=10)
            results.append({
                "temperature": t,
                "alpha": a,
                "student_accuracy": acc
            })
            
            if acc > best_acc:
                best_acc = acc
                best_params = {"temperature": t, "alpha": a}
                best_model = model

    # Save results
    df = pd.DataFrame(results)
    df.to_csv("output/sweep_results.csv", index=False)
    
    # Save best model
    if best_model:
        torch.save(best_model.state_dict(), "output/student/best_student_model.pth")
        
        # Get teacher params for metrics
        teacher = TeacherModel()
        teacher_params = get_model_params(teacher)
        student_params = get_model_params(best_model)
        
        metrics = {
            "accuracy": best_acc,
            "params": student_params,
            "best_temp": best_params["temperature"],
            "best_alpha": best_params["alpha"]
        }
        
        with open("output/student/best_student_metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)

    print("Sweep Complete. Best Accuracy:", best_acc)

if __name__ == "__main__":
    run_sweep()
Line 1-59/59 (100%)
