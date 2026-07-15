import subprocess

print("Predicting English...")
subprocess.run(["env/bin/python", "predict.py", "--data_dir", "eot_data/english", "--out", "predictions_english.csv"], check=True)

print("Predicting Hindi...")
subprocess.run(["env/bin/python", "predict.py", "--data_dir", "eot_data/hindi", "--out", "predictions_hindi.csv"], check=True)

print("Combining...")
with open("predictions.csv", "w") as f_out:
    with open("predictions_english.csv") as f_in:
        f_out.write(f_in.read())
    with open("predictions_hindi.csv") as f_in:
        # Skip header
        lines = f_in.readlines()[1:]
        f_out.writelines(lines)

print("Scoring English (Train)...")
subprocess.run(["env/bin/python", "starter/score.py", "--data_dir", "eot_data/english", "--pred", "predictions.csv"])

print("Scoring Hindi (Test)...")
subprocess.run(["env/bin/python", "starter/score.py", "--data_dir", "eot_data/hindi", "--pred", "predictions.csv"])
