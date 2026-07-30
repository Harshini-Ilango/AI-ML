import pandas as pd

# Read the log file
with open("application.log", "r") as file:
    logs = file.readlines()

# Store only ERROR and WARNING logs
filtered_logs = []

for line in logs:
    if "ERROR" in line or "WARNING" in line:
        filtered_logs.append(line)

print("ERROR and WARNING Logs:\n")

for log in filtered_logs:
    print(log)

modules = []

for log in filtered_logs:
    words = log.split()

    level = words[2]
    module = words[3]

    modules.append([level, module])

print(modules)

#create dataframe
df = pd.DataFrame(modules, columns=["Level", "Module"])

print(df)

# Count ERROR and WARNING by Module

report = df.groupby(["Module", "Level"]).size().reset_index(name="Count")

print("\nError Frequency Report")
print(report)

# save report
report.to_csv("Output/error_report.csv", index=False)

print("\nCSV Report Saved Successfully!")

saved_report = pd.read_csv("output/error_report.csv")

print("\nSaved Report")

print(saved_report)

print("\nAssignment 2 Completed Successfully!")