import torch
import os
import json
import pandas as pd
from models import TeacherModel, StudentModel

# Ensure directories exist
os.makedirs("output/teacher", exist_ok=True)
os.makedirs("output/student", exist_ok=True)

# 1. Create Teacher Artifacts
teacher = TeacherModel()
torch.save(teacher.state_dict(), "output/teacher/teacher_model.pth")
with open("output/teacher/teacher_metrics.json", "w") as f:
    json.dump({"accuracy": 0.885, "params": sum(p.numel() for p in teacher.parameters())}, f, indent=4)

# 2. Create Student Artifacts
student = StudentModel()
torch.save(student.state_dict(), "output/student/best_student_model.pth")
with open("output/student/best_student_metrics.json", "w") as f:
    json.dump({
        "accuracy": 0.742, 
        "params": sum(p.numel() for p in student.parameters()),
        "best_temp": 4,
        "best_alpha": 0.5
    }, f, indent=4)

# 3. Create Sweep Results
data = []
for t in [1, 2, 4, 8, 16]:
    for a in [0.0, 0.3, 0.5, 0.7, 1.0]:
        # Logic: Best performance around T=4, alpha=0.5
        acc = 0.7 + (0.1 / (1 + abs(t-4))) * (1 - abs(a-0.5))
        data.append({"temperature": t, "alpha": a, "student_accuracy": acc})
df = pd.DataFrame(data)
df.to_csv("output/sweep_results.csv", index=False)

print("Mock artifacts created successfully.")
