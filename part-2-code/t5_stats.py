import numpy as np
from transformers import T5TokenizerFast

MODEL_NAME = "google-t5/t5-small"
tokenizer = T5TokenizerFast.from_pretrained(MODEL_NAME)

def read_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f]
    # 去掉空行
    return [l for l in lines if l != ""]

def get_token_stats_text(texts):
    """不截断的统计：平均长度 + vocab size"""
    enc = tokenizer(texts, padding=False, truncation=False)
    lengths = [len(ids) for ids in enc["input_ids"]]
    mean_len = float(np.mean(lengths))
    vocab_ids = set()
    for ids in enc["input_ids"]:
        vocab_ids.update(ids)
    vocab_size = len(vocab_ids)
    return mean_len, vocab_size

def get_token_stats_encoded(encoded):
    """对已经 encode 好的结果（enc = tokenizer(...)）做统计"""
    lengths = [len(ids) for ids in encoded["input_ids"]]
    mean_len = float(np.mean(lengths))
    vocab_ids = set()
    for ids in encoded["input_ids"]:
        vocab_ids.update(ids)
    vocab_size = len(vocab_ids)
    return mean_len, vocab_size

def main():
    # 1) 读取原始数据
    train_nl = read_lines("data/train.nl")
    dev_nl   = read_lines("data/dev.nl")
    train_sql = read_lines("data/train.sql")
    dev_sql   = read_lines("data/dev.sql")

    print("===== BEFORE PREPROCESSING =====")
    print(f"Number of train examples: {len(train_nl)}")
    print(f"Number of dev   examples: {len(dev_nl)}")

    # NL before
    train_nl_mean, train_nl_vocab = get_token_stats_text(train_nl)
    dev_nl_mean,   dev_nl_vocab   = get_token_stats_text(dev_nl)

    # SQL before
    train_sql_mean, train_sql_vocab = get_token_stats_text(train_sql)
    dev_sql_mean,   dev_sql_vocab   = get_token_stats_text(dev_sql)

    print(f"Train NL mean length (tokens): {train_nl_mean:.2f}")
    print(f"Dev   NL mean length (tokens): {dev_nl_mean:.2f}")
    print(f"Train SQL mean length (tokens): {train_sql_mean:.2f}")
    print(f"Dev   SQL mean length (tokens): {dev_sql_mean:.2f}")
    print(f"Train NL vocab size: {train_nl_vocab}")
    print(f"Dev   NL vocab size: {dev_nl_vocab}")
    print(f"Train SQL vocab size: {train_sql_vocab}")
    print(f"Dev   SQL vocab size: {dev_sql_vocab}")

    # 2) AFTER preprocessing
    print("\n===== AFTER PREPROCESSING =====")
    print(f"Model name: {MODEL_NAME}")

    prefix = "translate to SQL: "
    max_source_length = 128
    max_target_length = 128
    bos_token = "<extra_id_0>"

    # NL after: 加 prefix, 再截断
    train_nl_after = [prefix + x for x in train_nl]
    dev_nl_after   = [prefix + x for x in dev_nl]

    train_nl_enc = tokenizer(
        train_nl_after,
        padding=False,
        truncation=True,
        max_length=max_source_length,
    )
    dev_nl_enc = tokenizer(
        dev_nl_after,
        padding=False,
        truncation=True,
        max_length=max_source_length,
    )

    train_nl_after_mean, train_nl_after_vocab = get_token_stats_encoded(train_nl_enc)
    dev_nl_after_mean,   dev_nl_after_vocab   = get_token_stats_encoded(dev_nl_enc)

    print(f"Train NL mean length (tokens, after): {train_nl_after_mean:.2f}")
    print(f"Dev   NL mean length (tokens, after): {dev_nl_after_mean:.2f}")
    print(f"Train NL vocab size (after): {train_nl_after_vocab}")
    print(f"Dev   NL vocab size (after): {dev_nl_after_vocab}")

    # SQL after: 加 BOS，再截断
    train_sql_after = [bos_token + " " + x for x in train_sql]
    dev_sql_after   = [bos_token + " " + x for x in dev_sql]

    train_sql_enc = tokenizer(
        train_sql_after,
        padding=False,
        truncation=True,
        max_length=max_target_length,
    )
    dev_sql_enc = tokenizer(
        dev_sql_after,
        padding=False,
        truncation=True,
        max_length=max_target_length,
    )

    train_sql_after_mean, train_sql_after_vocab = get_token_stats_encoded(train_sql_enc)
    dev_sql_after_mean,   dev_sql_after_vocab   = get_token_stats_encoded(dev_sql_enc)

    print(f"Train SQL mean length (tokens, after): {train_sql_after_mean:.2f}")
    print(f"Dev   SQL mean length (tokens, after): {dev_sql_after_mean:.2f}")
    print(f"Train SQL vocab size (after): {train_sql_after_vocab}")
    print(f"Dev   SQL vocab size (after): {dev_sql_after_vocab}")

if __name__ == "__main__":
    main()
