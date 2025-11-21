import os, argparse, random
from tqdm import tqdm

import torch
from torch.utils import _pytree as _torch_pytree

# --- 兼容老版本 PyTorch：实现一个带新签名的 wrapper，内部调用旧的 _register_pytree_node ---
if (not hasattr(_torch_pytree, "register_pytree_node")) and hasattr(_torch_pytree, "_register_pytree_node"):
    _orig_register = _torch_pytree._register_pytree_node

    def register_pytree_node_compat(
        node_type,
        flatten_fn,
        unflatten_fn,
        *,
        serialized_type_name=None,
        serialized_fields=None,
    ):
        # 旧版只需要前三个参数，忽略序列化信息
        return _orig_register(node_type, flatten_fn, unflatten_fn)

    _torch_pytree.register_pytree_node = register_pytree_node_compat

# 现在再导入 transformers，里面会用到 register_pytree_node（新签名），会调用上面的 wrapper
from transformers import GemmaTokenizerFast, GemmaForCausalLM
from transformers import GemmaTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig



from utils import set_random_seeds, compute_metrics, save_queries_and_records, compute_records
from prompting_utils import read_schema, extract_sql_query, save_logs
from load_data import load_prompting_data

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu') # you can add mps


def get_args():
    '''
    Arguments for prompting. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(
        description='Text-to-SQL experiments with prompting.')

    parser.add_argument('-s', '--shot', type=int, default=0,
                        help='Number of examples for k-shot learning (0 for zero-shot)')
    parser.add_argument('-p', '--ptype', type=int, default=0,
                        help='Prompt type')
    parser.add_argument('-m', '--model', type=str, default='gemma',
                        help='Model to use for prompting: gemma (gemma-1.1-2b-it) or codegemma (codegemma-7b-it)')
    parser.add_argument('-q', '--quantization', action='store_true',
                        help='Use a quantized version of the model (e.g. 4bits)')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed to help reproducibility')
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")
    args = parser.parse_args()
    return args


def create_prompt(sentence, k, train_examples, schema_text):
    examples_block = ""
    if k > 0 and len(train_examples) > 0:
        sampled = random.sample(train_examples, min(k, len(train_examples)))
        for nl_ex, sql_ex in sampled:
            examples_block += (
                f"Question: {nl_ex}\n"
                f"SQL: {sql_ex}\n\n"
            )

    prompt = (
        "You are an assistant that converts English questions to SQL for a flight database.\n"
        "Given a question, output only one SQL query starting with SELECT.\n\n"
    )

    if examples_block:
        prompt += examples_block

    prompt += f"Question: {sentence}\nSQL:"
    return prompt






def exp_kshot(tokenizer, model, inputs, k, train_examples, schema_text):
    """
    k-shot prompting experiments using the provided model and tokenizer.

    inputs: List[str] 自然语言问题
    k: few-shot 数量
    train_examples: [(nl, sql), ...]
    schema_text: schema 文本（目前没直接用到也无所谓）
    """
    raw_outputs = []
    extracted_queries = []

    MAX_NEW_TOKENS = 128
    model.eval()

    for i, sentence in tqdm(list(enumerate(inputs)), total=len(inputs)):
        prompt = create_prompt(sentence, k, train_examples, schema_text)

        # 1) 编码 prompt
        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(DEVICE)
        attention_mask = encoded["attention_mask"].to(DEVICE)

        # 2) 记录 prompt 的长度（token 数）
        input_len = input_ids.shape[1]

        # 3) 生成：outputs 里是 [prompt_tokens + generated_tokens]
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,       # greedy；想试 beam 可以加 num_beams=4
            )

        full_ids = outputs[0]                      # shape: [prompt_len + gen_len]
        gen_ids = full_ids[input_len:]             # 只拿生成部分
        full_text = tokenizer.decode(full_ids, skip_special_tokens=True)
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # 4) 在“生成部分”里抽 SQL
        extracted_query = extract_sql_query(gen_text)

        # debug：只看前几个样本
        if i < 3:
            print(f"\n====== SAMPLE {i} ======")
            print("PROMPT (truncated):")
            print(prompt[:400], "...\n")
            print("FULL TEXT (truncated):")
            print(full_text[:400], "...\n")
            print("GEN TEXT (truncated):")
            print(gen_text[:400], "...\n")
            print("EXTRACTED SQL:")
            print(repr(extracted_query), "\n")

        raw_outputs.append(full_text)
        extracted_queries.append(extracted_query)

    return raw_outputs, extracted_queries






def eval_outputs(extracted_queries, gt_sql_pth, model_sql_path, gt_record_path=None, model_record_path=None):
    '''
    Evaluate the outputs of the model by computing the metrics.

    Inputs:
        * extracted_queries: List[str], model 生成的 SQL
        * gt_sql_pth: ground-truth dev.sql 路径
        * model_sql_path: 要保存模型 SQL 的路径
        * gt_record_path: ground truth records 的 pkl 路径（可选）
        * model_record_path: 模型 records 的 pkl 路径（可选）
    '''
    # 先把模型 SQL + records 存起来（生成 .sql 和 .pkl）
    save_queries_and_records(extracted_queries, model_sql_path, model_record_path)

    # 再用统一的 compute_metrics 评估
    sql_em, record_em, record_f1, model_error_msgs = compute_metrics(
        gt_sql_pth,
        model_sql_path,
        gt_query_records=gt_record_path,
        model_query_records=model_record_path,
    )

    # 统计多少条是 SQL 执行时报错的
    num_err = sum(1 for msg in model_error_msgs if msg is not None and msg != "")
    error_rate = num_err / len(model_error_msgs) if model_error_msgs else 0.0

    return sql_em, record_em, record_f1, model_error_msgs, error_rate



def initialize_model_and_tokenizer(model_name, to_quantize=False):
    """
    Args:
        * model_name (str): "gemma" or "codegemma"
        * to_quantize (bool): only used for codegemma here
    """
    if model_name == "gemma":
        model_id = "google/gemma-1.1-2b-it"
        tokenizer = GemmaTokenizerFast.from_pretrained(model_id)
        # 用 fp16 + eager attention，避免 bfloat16 + cutlass 的 kernel 报错
        model = GemmaForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            attn_implementation="eager",  # 关键：不用 fused/cutlass sdp
        ).to(DEVICE)

    elif model_name == "codegemma":
        model_id = "google/codegemma-7b-it"
        tokenizer = GemmaTokenizer.from_pretrained(model_id)
        if to_quantize:
            nf4_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                config=nf4_config
            ).to(DEVICE)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16
            ).to(DEVICE)

    return tokenizer, model



def main():
    '''
    Note: this code serves as a basic template for the prompting task. You can but 
    are not required to use this pipeline.
    You can design your own pipeline, and you can also modify the code below.
    '''
    args = get_args()
    shot = args.shot
    ptype = args.ptype
    model_name = args.model
    to_quantize = args.quantization
    experiment_name = args.experiment_name

    set_random_seeds(args.seed)

    data_folder = 'data'
    train_x, train_y, dev_x, dev_y, test_x = load_prompting_data(data_folder)

    # Model and tokenizer
    tokenizer, model = initialize_model_and_tokenizer(model_name, to_quantize)

    # 读 schema
    schema_path = os.path.join("data", "flight_database.schema")
    schema_text = read_schema(schema_path)

    # 确保输出目录存在
    os.makedirs("results", exist_ok=True)
    os.makedirs("records", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # few-shot 示例池
    train_examples = list(zip(train_x, train_y))

    for eval_split in ["dev", "test"]:
        if eval_split == "dev":
            eval_x = dev_x

            raw_outputs, extracted_queries = exp_kshot(
                tokenizer, model, eval_x, shot, train_examples, schema_text
            )

            model_sql_path = os.path.join(f'results/gemma_{experiment_name}_dev.sql')
            model_record_path = os.path.join(f'records/gemma_{experiment_name}_dev.pkl')

            gt_sql_path = os.path.join('data', 'dev.sql')
            gt_record_path = os.path.join('records', 'ground_truth_dev.pkl')

            sql_em, record_em, record_f1, model_error_msgs, error_rate = eval_outputs(
                extracted_queries,
                gt_sql_pth=gt_sql_path,
                model_sql_path=model_sql_path,
                gt_record_path=gt_record_path,
                model_record_path=model_record_path,
            )
            print(f"{eval_split} set results: ")
            print(f"Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
            print(f"{eval_split} set results: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

            log_path = os.path.join("logs", f"gemma_{experiment_name}_{eval_split}.log")
            save_logs(log_path, sql_em, record_em, record_f1, model_error_msgs)

        else:
            eval_x = test_x

            raw_outputs, extracted_queries = exp_kshot(
                tokenizer, model, eval_x, shot, train_examples, schema_text
            )

            model_sql_path = os.path.join(f'results/gemma_{experiment_name}_test.sql')
            model_record_path = os.path.join(f'records/gemma_{experiment_name}_test.pkl')

            save_queries_and_records(extracted_queries, model_sql_path, model_record_path)
            print(f"Saved test predictions to {model_sql_path} and {model_record_path}")




if __name__ == "__main__":
    main()