import csv
import subprocess

print("Running Predict on English...")
subprocess.run(["env/bin/python", "predict.py", "--data_dir", "eot_data/english", "--out", "predictions_english.csv"], check=True)

print("Running Predict on Hindi...")
subprocess.run(["env/bin/python", "predict.py", "--data_dir", "eot_data/hindi", "--out", "predictions_hindi.csv"], check=True)

print("Combining predictions...")
with open("predictions.csv", "w", newline="") as out:
    w = csv.writer(out)
    
    # Write english
    with open("predictions_english.csv") as f1:
        reader = csv.reader(f1)
        header = next(reader)
        w.writerow(header)
        for row in reader:
            w.writerow(row)
            
    # Write hindi
    with open("predictions_hindi.csv") as f2:
        reader = csv.reader(f2)
        next(reader) # skip header
        for row in reader:
            w.writerow(row)

print("Done generating predictions.csv!")
