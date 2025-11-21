import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Dataset for the T5 text-to-SQL task.

        * Uses 'google-t5/t5-small' tokenizer for both encoder and decoder.
        * Encoder input:  "translate to SQL: " + natural language query
        * Decoder target: "<extra_id_0> " + SQL query
        * For train/dev, we store encoder/decoder sequences.
        * For test, we only have natural language queries (no SQL).
        '''
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')

        # containers
        self.encoder_input_ids = []
        self.encoder_attention_masks = []
        self.decoder_input_ids = []        # only for train/dev
        self.decoder_target_ids = []       # only for train/dev
        self.initial_decoder_inputs = []   # BOS token for each example

        self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        nl_path = os.path.join(data_folder, f"{split}.nl")
        nl_lines = load_lines(nl_path)

        prefix = "translate to SQL: "
        bos_token = "<extra_id_0>"
        max_source_length = 128
        max_target_length = 128

        if split != "test":
            sql_path = os.path.join(data_folder, f"{split}.sql")
            sql_lines = load_lines(sql_path)
            assert len(nl_lines) == len(sql_lines), "NL and SQL line counts must match."

            for nl, sql in zip(nl_lines, sql_lines):
                # Encoder side: prefix + NL
                encoder_text = prefix + nl
                enc = tokenizer(
                    encoder_text,
                    padding=False,
                    truncation=True,
                    max_length=max_source_length,
                )
                encoder_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
                encoder_mask = torch.tensor(enc["attention_mask"], dtype=torch.long)

                # Decoder side: BOS + SQL
                target_text = bos_token + " " + sql
                dec = tokenizer(
                    target_text,
                    padding=False,
                    truncation=True,
                    max_length=max_target_length,
                )
                full_target_ids = dec["input_ids"]
                # teacher forcing: input = [BOS, ..., second_last], target = [second, ..., last]
                if len(full_target_ids) < 2:
                    # 极端情况下太短，直接跳过；一般不会发生
                    continue

                decoder_in_ids = torch.tensor(full_target_ids[:-1], dtype=torch.long)
                decoder_tgt_ids = torch.tensor(full_target_ids[1:], dtype=torch.long)
                initial_dec = torch.tensor([full_target_ids[0]], dtype=torch.long)  # BOS

                self.encoder_input_ids.append(encoder_ids)
                self.encoder_attention_masks.append(encoder_mask)
                self.decoder_input_ids.append(decoder_in_ids)
                self.decoder_target_ids.append(decoder_tgt_ids)
                self.initial_decoder_inputs.append(initial_dec)
        else:
            # test 集只有 NL，没有 SQL
            bos_id = tokenizer.convert_tokens_to_ids(bos_token)
            for nl in nl_lines:
                encoder_text = prefix + nl
                enc = tokenizer(
                    encoder_text,
                    padding=False,
                    truncation=True,
                    max_length=max_source_length,
                )
                encoder_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
                encoder_mask = torch.tensor(enc["attention_mask"], dtype=torch.long)
                initial_dec = torch.tensor([bos_id], dtype=torch.long)

                self.encoder_input_ids.append(encoder_ids)
                self.encoder_attention_masks.append(encoder_mask)
                self.initial_decoder_inputs.append(initial_dec)

    def __len__(self):
        return len(self.encoder_input_ids)

    def __getitem__(self, idx):
        if self.split != "test":
            return (
                self.encoder_input_ids[idx],
                self.encoder_attention_masks[idx],
                self.decoder_input_ids[idx],
                self.decoder_target_ids[idx],
                self.initial_decoder_inputs[idx],
            )
        else:
            return (
                self.encoder_input_ids[idx],
                self.encoder_attention_masks[idx],
                self.initial_decoder_inputs[idx],
            )


def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and dev.

    Returns:
        encoder_ids: B x T
        encoder_mask: B x T
        decoder_inputs: B x T'
        decoder_targets: B x T'
        initial_decoder_inputs: B x 1
    '''
    # batch element: (enc_ids, enc_mask, dec_in, dec_tgt, init_dec)
    encoder_ids_list = []
    encoder_mask_list = []
    decoder_in_list = []
    decoder_tgt_list = []
    initial_dec_list = []

    for item in batch:
        encoder_ids_list.append(item[0])
        encoder_mask_list.append(item[1])
        decoder_in_list.append(item[2])
        decoder_tgt_list.append(item[3])
        initial_dec_list.append(item[4])

    encoder_ids = pad_sequence(encoder_ids_list, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = pad_sequence(encoder_mask_list, batch_first=True, padding_value=0)

    decoder_inputs = pad_sequence(decoder_in_list, batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(decoder_tgt_list, batch_first=True, padding_value=PAD_IDX)

    initial_decoder_inputs = pad_sequence(initial_dec_list, batch_first=True, padding_value=PAD_IDX)

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs


def test_collate_fn(batch):
    '''
    Collation function for test set.

    Returns:
        encoder_ids: B x T
        encoder_mask: B x T
        initial_decoder_inputs: B x 1
    '''
    encoder_ids_list = []
    encoder_mask_list = []
    initial_dec_list = []

    for item in batch:
        encoder_ids_list.append(item[0])
        encoder_mask_list.append(item[1])
        initial_dec_list.append(item[2])

    encoder_ids = pad_sequence(encoder_ids_list, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = pad_sequence(encoder_mask_list, batch_first=True, padding_value=0)
    initial_decoder_inputs = pad_sequence(initial_dec_list, batch_first=True, padding_value=PAD_IDX)

    return encoder_ids, encoder_mask, initial_decoder_inputs


def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, "train.nl"))
    train_y = load_lines(os.path.join(data_folder, "train.sql"))
    dev_x   = load_lines(os.path.join(data_folder, "dev.nl"))
    dev_y   = load_lines(os.path.join(data_folder, "dev.sql"))
    test_x  = load_lines(os.path.join(data_folder, "test.nl"))
    return train_x, train_y, dev_x, dev_y, test_x

