# inspect_errors.py
import pickle

# 1. 读 dev 的 NL / gold SQL / predicted SQL
with open("data/dev.nl", "r") as f:
    dev_nl = [l.strip() for l in f]

with open("data/dev.sql", "r") as f:
    dev_sql = [l.strip() for l in f]

with open("results/t5_ft_ft_experiment_lr5e-5_beam4_dev.sql", "r") as f:
    pred_sql = [l.strip() for l in f]

assert len(dev_nl) == len(dev_sql) == len(pred_sql)

# 2. 读预测 records 和 error_msgs
with open("records/t5_ft_ft_experiment_lr5e-5_beam4_dev.pkl", "rb") as f:
    pred_records, error_msgs = pickle.load(f)

print("Total dev examples:", len(dev_nl))

# 3. 打印前若干条有代表性的错误，用来做 qualitative 表
count = 0
for i in range(len(dev_nl)):
    if dev_sql[i] == pred_sql[i]:
        continue  # 这一条是正确的，就跳过

    print("=" * 60)
    print(f"Index: {i}")
    print("NL Question:", dev_nl[i])
    print("GOLD SQL:", dev_sql[i])
    print("PRED SQL:", pred_sql[i])
    print("Error msg:", error_msgs[i])

    count += 1
    if count >= 20:  # 打印 20 条看看就行
        break

# 4. 粗略统计 Execution error 和非 Execution error 的数量
exec_err = sum(1 for msg in error_msgs if msg is not None and msg != "")
print("\nExecution error count:", exec_err)
print("Execution error rate: %.2f%%" % (100.0 * exec_err / len(error_msgs)))
